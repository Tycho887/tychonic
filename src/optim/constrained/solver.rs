//! Rust interior-point batch fitting for Cartesian state and optional drag.
use super::{
    ConstrainedRangeRateProblem, ContactPointing, DEFAULT_SCALES, Loss, SolveStatus,
    initialization,
    loss::{FitPoint, RateLoss},
};
use crate::kernels::{KernelError, M7, V7};
use crate::optim::ContactId;
use ripopt::{NlpProblem, SolverOptions};
use std::{cell::Cell, collections::BTreeMap, fmt};

/// Tolerances apply to the scaled NLP and the final physical cone check respectively.
#[derive(Debug)]
pub struct FitOptions {
    pub loss: Loss,
    /// Transition scale in whitened range-rate units (measurement standard deviations).
    pub f_scale: f64,
    pub scales: [f64; 7],
    pub max_iterations: usize,
    pub tolerance: f64,
    pub angular_tolerance_rad: f64,
}
impl Default for FitOptions {
    fn default() -> Self {
        Self {
            loss: Loss::L2,
            f_scale: 1.,
            scales: DEFAULT_SCALES,
            max_iterations: 200,
            tolerance: 1e-5,
            angular_tolerance_rad: 1e-8,
        }
    }
}

#[derive(Debug)]
pub struct ConstrainedFit {
    /// Physical state followed by the fitted or configured fixed drag coefficient.
    pub parameters: V7,
    pub biases: BTreeMap<ContactId, f64>,
    pub rss: f64,
    /// Sum of the selected loss evaluated at the returned orbit and biases.
    pub objective_cost: f64,
    pub pointings: Vec<ContactPointing>,
    pub status: SolveStatus,
    pub iterations: usize,
    pub sensitivity_evaluations: usize,
    pub worst_violation_rad: f64,
}

#[derive(Debug)]
pub enum FitError {
    ConflictingPointings {
        first: ContactId,
        second: ContactId,
        time: satkit::Instant,
    },
    Evaluation(KernelError),
    Solver {
        status: SolveStatus,
        iterations: usize,
    },
    InfeasibleResult {
        drag: f64,
        worst_violation_rad: f64,
    },
}
impl fmt::Display for FitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Evaluation(e) => e.fmt(f),
            Self::ConflictingPointings {
                first,
                second,
                time,
            } => write!(
                f,
                "disjoint pointing cones for contacts {first} and {second} at {time:?}"
            ),
            Self::Solver { status, iterations } => write!(
                f,
                "ripopt stopped with {status:?} after {iterations} iterations"
            ),
            Self::InfeasibleResult {
                drag,
                worst_violation_rad,
            } => write!(
                f,
                "returned orbit violates physical bounds (drag {drag}, angular excess {worst_violation_rad} rad)"
            ),
        }
    }
}
impl std::error::Error for FitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(e) => Some(e),
            _ => None,
        }
    }
}
impl From<KernelError> for FitError {
    fn from(e: KernelError) -> Self {
        Self::Evaluation(e)
    }
}

#[derive(Default)]
struct Cache {
    point: Option<([f64; 7], FitPoint)>,
    error: Option<KernelError>,
    evaluations: usize,
}

struct Adapter<'a> {
    model: &'a ConstrainedRangeRateProblem,
    loss: RateLoss<'a>,
    origin: V7,
    basis: M7,
    initial: Vec<f64>,
    // ripopt requires shared callback receivers. Each sequential solve owns this cache.
    cache: Cell<Cache>,
}

impl<'a> Adapter<'a> {
    fn new(
        model: &'a ConstrainedRangeRateProblem,
        options: &FitOptions,
    ) -> Result<Self, KernelError> {
        let loss = RateLoss::new(model, options.loss, options.f_scale);
        let start = initialization::prepare(model, &loss, &options.scales)?;
        let initialization::Start {
            origin,
            basis,
            initial,
            value,
            evaluations,
        } = start;
        let mut coordinates = initial[..model.orbit_columns()].to_vec();
        coordinates.extend_from_slice(&value.offsets);
        let cache = Cache {
            point: Some((initial, value)),
            evaluations,
            error: None,
        };
        Ok(Self {
            model,
            loss,
            origin,
            basis,
            initial: coordinates,
            cache: cache.into(),
        })
    }

    fn scaled_gradient(&self, physical: &[f64; 7], out: &mut [f64]) {
        let scaled = self.basis.transpose() * V7::from_slice(physical);
        out.copy_from_slice(&scaled.as_slice()[..out.len()]);
    }

    fn physical(&self, x: &[f64; 7]) -> V7 {
        let seed = &self.origin;
        let mut result = seed + self.basis * V7::from_slice(x);
        if self.model.orbit_columns() == 7 && x[6] == -seed[6] / self.basis[(6, 6)] {
            result[6] = 0.;
        }
        result
    }

    fn refresh(
        &self,
        cache: &mut Cache,
        key: &[f64; 7],
        offsets: &[f64],
    ) -> Result<(), KernelError> {
        if let Some((previous, point)) = &mut cache.point
            && previous == key
        {
            if point.offsets != offsets {
                point.objective = self.loss.evaluate(&point.orbit.rates, offsets)?;
                point.offsets.copy_from_slice(offsets);
            }
            return Ok(());
        }
        cache.evaluations += 1;
        let orbit = self.model.projected_orbit(&self.physical(key))?;
        cache.point = Some((*key, self.loss.point(orbit, offsets.to_vec())?));
        Ok(())
    }

    fn read(&self, x: &[f64], write: impl FnOnce(&FitPoint)) -> bool {
        if x.len() != self.initial.len() {
            return false;
        }
        let (orbit, offsets) = x.split_at(self.model.orbit_columns());
        let key = orbit_key(orbit);
        let mut cache = self.cache.take();
        cache.error = self.refresh(&mut cache, &key, offsets).err();
        if cache.error.is_some() {
            cache.point = None;
        }
        let valid = cache.point.is_some();
        if let Some((_, value)) = &cache.point {
            write(value);
        }
        self.cache.set(cache);
        valid
    }
}
// Physical derivatives retain their public seven-slot representation. Fixed
// drag has no solver coordinate, derivative, bound or finite-difference arc.
fn orbit_key(coordinates: &[f64]) -> [f64; 7] {
    let mut key = [0.; 7];
    key[..coordinates.len()].copy_from_slice(coordinates);
    key
}

impl NlpProblem for Adapter<'_> {
    fn num_variables(&self) -> usize {
        self.initial.len()
    }
    fn num_constraints(&self) -> usize {
        self.model.selected_pointings().len()
    }
    fn bounds(&self, lower: &mut [f64], upper: &mut [f64]) {
        lower.fill(f64::NEG_INFINITY);
        upper.fill(f64::INFINITY);
        if self.model.orbit_columns() == 7 {
            lower[6] = -self.origin[6] / self.basis[(6, 6)];
        }
    }
    fn constraint_bounds(&self, lower: &mut [f64], upper: &mut [f64]) {
        lower.fill(f64::NEG_INFINITY);
        upper.fill(1.);
    }
    fn initial_point(&self, x: &mut [f64]) {
        x.copy_from_slice(&self.initial);
    }
    fn objective(&self, x: &[f64], _: bool, out: &mut f64) -> bool {
        self.read(x, |v| *out = v.objective.cost)
    }
    fn gradient(&self, x: &[f64], _: bool, out: &mut [f64]) -> bool {
        self.read(x, |v| {
            let (orbit, biases) = out.split_at_mut(self.model.orbit_columns());
            self.scaled_gradient(&v.objective.orbit_gradient, orbit);
            biases.copy_from_slice(&v.objective.bias_gradient);
        }) && out.iter().all(|v| v.is_finite())
    }
    fn constraints(&self, x: &[f64], _: bool, out: &mut [f64]) -> bool {
        self.read(x, |v| out.copy_from_slice(&v.orbit.pointing.cone_values))
    }
    fn jacobian_structure(&self) -> (Vec<usize>, Vec<usize>) {
        (0..self.num_constraints())
            .flat_map(|row| (0..self.model.orbit_columns()).map(move |k| (row, k)))
            .unzip()
    }
    fn jacobian_values(&self, x: &[f64], _: bool, out: &mut [f64]) -> bool {
        self.read(x, |v| {
            for (row, jac) in out
                .chunks_exact_mut(self.model.orbit_columns())
                .zip(&v.orbit.pointing.cone_jacobian)
            {
                self.scaled_gradient(jac, row);
            }
        }) && out.iter().all(|v| v.is_finite())
    }
    fn hessian_structure(&self) -> (Vec<usize>, Vec<usize>) {
        (vec![], vec![])
    }
    fn hessian_values(&self, _: &[f64], _: bool, _: f64, _: &[f64], out: &mut [f64]) -> bool {
        out.is_empty()
    }
}

/// Minimize the selected range-rate loss with hard circular FOV constraints.
pub fn fit_constrained_range_rate(
    model: &ConstrainedRangeRateProblem,
    options: &FitOptions,
) -> Result<ConstrainedFit, FitError> {
    validate_options(options)?;
    if let Some((a, b)) = model.conflicting_pointings() {
        return Err(FitError::ConflictingPointings {
            first: a.contact,
            second: b.contact,
            time: a.time,
        });
    }
    let mut adapter = Adapter::new(model, options)?;
    let mut settings = SolverOptions {
        hessian_approximation_lbfgs: true,
        enable_preprocessing: false,
        detect_linear_constraints: false,
        bound_relax_factor: 0.,
        print_level: 0,
        tol: options.tolerance,
        constr_viol_tol: options.tolerance,
        max_iter: options.max_iterations,
        ..Default::default()
    };
    let result = solve_with_barrier_retry(&mut adapter, &mut settings);
    let failure = || FitError::Solver {
        status: result.status,
        iterations: result.iterations,
    };
    if !matches!(
        result.status,
        SolveStatus::Optimal | SolveStatus::Acceptable
    ) {
        return Err(adapter
            .cache
            .into_inner()
            .error
            .map(FitError::from)
            .unwrap_or_else(failure));
    }
    let orbit = result.x.get(..model.orbit_columns()).ok_or_else(failure)?;
    let parameters = adapter.physical(&orbit_key(orbit));
    let valid = adapter.read(&result.x, |_| {});
    let cache = adapter.cache.into_inner();
    let (_, evaluation) = cache
        .point
        .filter(|_| valid)
        .ok_or_else(|| cache.error.map(FitError::from).unwrap_or_else(failure))?;
    let worst_violation_rad = evaluation.orbit.pointing.worst_violation_rad;
    if parameters[6] < 0. || worst_violation_rad > options.angular_tolerance_rad {
        return Err(FitError::InfeasibleResult {
            drag: parameters[6],
            worst_violation_rad,
        });
    }
    Ok(ConstrainedFit {
        parameters,
        biases: model
            .contacts
            .iter()
            .copied()
            .zip(
                adapter
                    .loss
                    .physical_biases(evaluation.orbit.mean_biases, &evaluation.offsets)?,
            )
            .collect(),
        rss: evaluation.objective.rss,
        objective_cost: evaluation.objective.cost,
        pointings: model.selected_pointings().copied().collect(),
        status: result.status,
        iterations: result.iterations,
        sensitivity_evaluations: cache.evaluations,
        worst_violation_rad,
    })
}

// A stalled line search can discard a feasible iterate before satisfying
// stationarity. Retry with an adaptive barrier from the validated start, sharing
// the caller's iteration budget. Only a solver-confirmed termination is accepted.
fn solve_with_barrier_retry(
    adapter: &mut Adapter<'_>,
    settings: &mut SolverOptions,
) -> ripopt::SolveResult {
    let first = ripopt::solve(adapter, settings);
    if first.status != SolveStatus::NumericalError
        || first.iterations >= settings.max_iter
        || adapter.cache.get_mut().error.is_some()
    {
        return first;
    }
    settings.max_iter -= first.iterations;
    settings.mu_strategy_adaptive = true;
    let mut retry = ripopt::solve(adapter, settings);
    retry.iterations += first.iterations;
    retry
}

fn validate_options(options: &FitOptions) -> Result<(), FitError> {
    if !options.f_scale.is_finite() || options.f_scale <= 0. {
        return Err(KernelError::InvalidInput("f_scale must be finite and positive").into());
    }
    if !(options.scales.iter().all(|s| s.is_finite() && *s > 0.)
        && options.tolerance.is_finite()
        && options.tolerance > 0.
        && options.angular_tolerance_rad.is_finite()
        && options.angular_tolerance_rad >= 0.)
    {
        return Err(KernelError::InvalidInput("invalid NLP scales or tolerances").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{kernels::*, optim::ContactRangeRate, satkit::Instant};

    fn model_with_unequal_sigmas() -> ConstrainedRangeRateProblem {
        use crate::{numeris::DynVector, satkit::Duration};
        let epoch = Instant::from_date(2024, 1, 1).unwrap();
        let times = [0., 10., 30., 60., 90.].map(|s| epoch + Duration::from_seconds(s));
        let site = GroundStation {
            lat_deg: 25.,
            lon_deg: -70.,
            alt_m: 100.,
        };
        let seed = V7::from_slice(&[6.7e6, 0., 0., 0., 7600., 400., 0.02]);
        let config = PropagationConfig::new(
            epoch,
            od_prop_settings(),
            ParameterMode::StateAndDrag { delta_cd: 1e-4 },
        )
        .unwrap();
        let sens = config
            .sample(&DynVector::from_slice(seed.as_slice()), &times)
            .unwrap();
        let geometry = PreparedGeometry::new(&times, &[site; 5]).unwrap();
        let mut rates = Vec::new();
        for (i, station) in geometry.iter_rows().enumerate() {
            let state = &sens.states()[i];
            let predicted = range_rate_partial(
                &r_of(state),
                &v_of(state),
                station.position(),
                station.velocity(),
            )
            .unwrap()
            .0;
            rates.push(ContactRangeRate {
                contact: ContactId::new(if i == 1 { 1 } else { 0 }),
                station: site,
                time: times[i],
                range_rate: predicted + [0.4, -10., 1.3, 0.1, 0.3][i],
            });
        }
        ConstrainedRangeRateProblem::new(
            config,
            seed,
            &rates,
            &[0.1, 0.4, 0.12, 0.2, 0.08],
            &[],
            1.,
            Default::default(),
        )
        .unwrap()
    }

    #[test]
    fn joint_gradients_and_bias_only_cache_refresh() {
        let model = model_with_unequal_sigmas();
        for loss in [Loss::Huber, Loss::Cauchy] {
            let rates = RateLoss::new(&model, loss, 1.5);
            let seed = rates
                .initial_point(model.projected_orbit(model.seed()).unwrap())
                .unwrap();
            let biases = rates
                .physical_biases(seed.orbit.mean_biases, &seed.offsets)
                .unwrap();
            assert!((biases[0] - 0.35).abs() < 1e-8);
            assert!((biases[1] + 10.).abs() < 1e-8);
            let options = FitOptions {
                loss,
                f_scale: 1.5,
                ..Default::default()
            };
            let mut adapter = Adapter::new(&model, &options).unwrap();
            // Only the multi-reading pass adds a variable.
            assert_eq!(adapter.num_variables(), 8);
            let mut x = [0.; 8];
            adapter.initial_point(&mut x);
            let calls = adapter.cache.get_mut().evaluations;
            let mut gradient = [0.; 8];
            x[7] += 0.5;
            assert!(adapter.gradient(&x, true, &mut gradient));
            assert_eq!(calls, adapter.cache.get_mut().evaluations);
            for k in 0..8 {
                let mut plus = x;
                let mut minus = x;
                let h = 1e-3;
                plus[k] += h;
                minus[k] -= h;
                let (mut high, mut low) = (0., 0.);
                assert!(adapter.objective(&plus, true, &mut high));
                assert!(adapter.objective(&minus, true, &mut low));
                let fd = (high - low) / (2. * h);
                assert!(
                    (gradient[k] - fd).abs() < 2e-4 + 1e-3 * fd.abs(),
                    "{loss:?} column {k}: {} vs {fd}",
                    gradient[k]
                );
            }
        }
    }

    #[test]
    fn callbacks_share_exact_key_and_invalidate_failed_refresh() {
        let epoch = Instant::from_date(2024, 1, 1).unwrap();
        let site = GroundStation {
            lat_deg: 0.,
            lon_deg: 0.,
            alt_m: 0.,
        };
        let rate = ContactRangeRate {
            contact: ContactId::new(1),
            station: site,
            time: epoch,
            range_rate: 432.,
        };
        let config = PropagationConfig::new(
            epoch,
            od_prop_settings(),
            ParameterMode::StateAndDrag { delta_cd: 1e-4 },
        )
        .unwrap();
        let model = ConstrainedRangeRateProblem::new(
            config,
            V7::from_slice(&[6.7e6, 0., 0., 0., 7600., 400., 0.]),
            &[rate],
            &[1.],
            &[],
            1.,
            Default::default(),
        )
        .unwrap();
        let mut adapter = Adapter::new(&model, &FitOptions::default()).unwrap();
        let mut x = [0.; 7];
        let mut f = -1.;
        assert!(adapter.objective(&x, true, &mut f));
        assert_eq!(f, 0.); // one rate sample is completely absorbed by its pass bias
        assert!(adapter.constraints(&x, true, &mut []));
        assert!(adapter.gradient(&x, false, &mut [0.; 7]));
        assert!(adapter.jacobian_values(&x, true, &mut []));
        assert_eq!(adapter.cache.get_mut().evaluations, 1);
        x[6] = -0.1;
        assert!(!adapter.objective(&x, false, &mut f));
        assert!(adapter.cache.get_mut().point.is_none());
        assert!(adapter.cache.get_mut().error.is_some());
        x[6] = 0.;
        assert!(adapter.gradient(&x, false, &mut [0.; 7]));
        assert_eq!(adapter.cache.get_mut().evaluations, 3);
        assert!(adapter.cache.get_mut().error.is_none());
    }
}
