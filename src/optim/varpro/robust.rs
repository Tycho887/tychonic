//! Joint IRLS for the nonlinear orbit and linear contact offsets.
use super::{ContactBiasMap, ContactBiasProblem};
use crate::kernels::{Evaluation, KernelError, Result};
use crate::optim::{DEFAULT_SCALES, FitError, constrained::Loss, lm, parameter_covariance};
use numeris::{
    DynVector,
    optim::{LmSettings, OptimError},
};

/// Point estimate. Doppler weights are psi(r)/r in original range-rate row order.
#[derive(Debug)]
pub struct RobustContactFit {
    pub parameters: DynVector<f64>,
    pub biases: Vec<f64>,
    pub iterations: usize,
    pub rss: f64,
    pub objective_cost: f64,
    pub doppler_weights: Vec<f64>,
}

struct Point {
    fit: RobustContactFit,
    // Residual includes the current contact offsets, Jacobian is for the orbit.
    evaluation: Evaluation,
}

impl Point {
    fn new(
        mut evaluation: Evaluation,
        parameters: DynVector<f64>,
        biases: Vec<f64>,
        map: &ContactBiasMap,
        loss: Loss,
        scale: f64,
    ) -> Result<Self> {
        let mut objective_cost = 0.0;
        let mut doppler_weights = Vec::with_capacity(map.bias_rows());
        for (i, contact) in map.row_contact.iter().enumerate() {
            let r = &mut evaluation.residual[i];
            if let Some(k) = contact {
                *r += map.row_weight[i] * biases[*k];
                let (cost, slope) = loss.cost_slope(*r, scale);
                objective_cost += cost;
                doppler_weights.push(if *r == 0.0 { 1.0 } else { slope / *r });
            } else {
                objective_cost += 0.5 * *r * *r;
            }
        }
        let rss = evaluation.rss();
        if !rss.is_finite() || !objective_cost.is_finite() {
            return Err(KernelError::Numerical("nonfinite contact objective"));
        }
        let fit = RobustContactFit {
            parameters,
            biases,
            iterations: 0,
            rss,
            objective_cost,
            doppler_weights,
        };
        Ok(Self { fit, evaluation })
    }

    fn weight(&self, row: usize) -> f64 {
        self.fit.doppler_weights.get(row).copied().unwrap_or(1.0)
    }

    fn weighted_model(&self, map: &ContactBiasMap) -> Result<(Evaluation, ContactBiasMap)> {
        let raw = &self.evaluation;
        let mut weighted = Evaluation::default();
        weighted.resize(raw.residual.len(), raw.jacobian.ncols())?;
        let mut column = Vec::with_capacity(raw.residual.len());
        for (i, &weight) in map.row_weight.iter().enumerate() {
            let root = self.weight(i).sqrt();
            column.push(root * weight);
            weighted.residual[i] = root * raw.residual[i];
            for (k, scale) in DEFAULT_SCALES.iter().enumerate().take(raw.jacobian.ncols()) {
                weighted.jacobian[(i, k)] = root * raw.jacobian[(i, k)] * scale;
            }
        }
        let projector = ContactBiasMap::new(&map.row_contact, &column, map.contacts())?;
        Ok((weighted, projector))
    }

    // Project the reweighted contact columns from both sides, solve for the
    // orbit, then back-substitute for the bias step.
    fn direction(&self, map: &ContactBiasMap) -> Result<Direction> {
        let raw = &self.evaluation;
        let (mut weighted, projector) = self.weighted_model(map)?;
        let bias_gradient = projector.solve(&weighted.residual)?;
        let bias_gradient_norm_sq: f64 = bias_gradient
            .iter()
            .zip(&projector.norm)
            .map(|(b, n)| b * b * n)
            .sum();
        projector.project(&mut weighted)?;
        let j = &weighted.jacobian;
        let gradient = lm::gradient(j, &weighted.residual)?;
        let factor = (j.transpose() * j)
            .cholesky()
            .map_err(|_| KernelError::Singular)?;
        let scaled = factor.solve(&gradient);
        let orbit = DynVector::from_vec(
            scaled
                .as_slice()
                .iter()
                .zip(DEFAULT_SCALES)
                .map(|(s, k)| -s * k)
                .collect(),
        );
        let linear: Vec<f64> = (0..raw.jacobian.nrows())
            .map(|i| {
                (0..orbit.len())
                    .map(|k| raw.jacobian[(i, k)] * orbit[k])
                    .sum()
            })
            .collect();
        let mut residual = DynVector::zeros(linear.len());
        for i in 0..residual.len() {
            let root = self.weight(i).sqrt();
            residual[i] = root * (raw.residual[i] + linear[i]);
        }
        let biases = projector.solve(&residual)?;
        let mut reduction = 0.0;
        for (i, &contact) in map.row_contact.iter().enumerate() {
            let delta = linear[i] + contact.map_or(0.0, |k| map.row_weight[i] * biases[k]);
            reduction += self.weight(i) * delta * delta;
        }
        let bias_step_sq: f64 = biases
            .iter()
            .zip(&projector.norm)
            .map(|(b, n)| b * b * n)
            .sum();
        Ok(Direction {
            gradient_norm: gradient.norm().hypot(bias_gradient_norm_sq.sqrt()),
            step_norm: scaled.norm().hypot(bias_step_sq.sqrt()),
            orbit,
            biases,
            predicted: 0.5 * reduction,
            projected: weighted,
        })
    }
}

struct Direction {
    gradient_norm: f64,
    step_norm: f64,
    orbit: DynVector<f64>,
    biases: Vec<f64>,
    predicted: f64,
    projected: Evaluation,
}

fn median_biases(e: &Evaluation, map: &ContactBiasMap) -> Vec<f64> {
    map.rows_by_contact()
        .iter()
        .map(|group| {
            let mut offsets: Vec<_> = group
                .iter()
                .map(|&i| -e.residual[i] / map.row_weight[i])
                .collect();
            offsets.sort_unstable_by(f64::total_cmp);
            let mid = offsets.len() / 2;
            0.5 * offsets[mid] + 0.5 * offsets[(offsets.len() - 1) / 2]
        })
        .collect()
}

fn line_search(
    problem: &ContactBiasProblem,
    point: &Point,
    step: &Direction,
    loss: Loss,
    scale: f64,
    tolerance: f64,
) -> Result<(Point, bool)> {
    let mut fraction = 1.0;
    for _ in 0..24 {
        let x = DynVector::from_vec(
            point
                .fit
                .parameters
                .as_slice()
                .iter()
                .zip(step.orbit.as_slice())
                .map(|(v, d)| v + fraction * d)
                .collect(),
        );
        if x.len() == 6 || x[6] >= 0.0 {
            let biases = point
                .fit
                .biases
                .iter()
                .zip(&step.biases)
                .map(|(b, d)| b + fraction * d)
                .collect();
            let next = Point::new(problem.evaluate(&x)?, x, biases, &problem.map, loss, scale)?;
            let change = point.fit.objective_cost - next.fit.objective_cost;
            let converged = step.predicted <= tolerance && change.abs() <= tolerance;
            if change > 0.0 || converged {
                return Ok((next, converged));
            }
        }
        fraction *= 0.5;
    }
    Err(KernelError::Numerical(
        "IRLS line search could not reduce the contact objective",
    ))
}

/// Fit a fixed-drag orbit with Huber Doppler, contact offsets and one Gaussian
/// orbit prior. Prior rows have unit quadratic weight and no contact column.
pub fn fit_huber_contacts_map(
    mut problem: ContactBiasProblem,
    guess: &DynVector<f64>,
    mean: DynVector<f64>,
    covariance: &numeris::DynMatrix<f64>,
    scale: f64,
    settings: &LmSettings<f64>,
) -> std::result::Result<RobustContactFit, FitError> {
    if guess.len() != 6 {
        return Err(KernelError::InvalidInput("Huber orbit prior requires six parameters").into());
    }
    problem.inner = problem.inner.with_prior(mean, covariance)?;
    let rows = problem.inner.rows();
    problem.map.row_contact.resize(rows, None);
    problem.map.row_weight.resize(rows, 0.0);
    fit_robust_contacts(&problem, guess, Loss::Huber, scale, settings)
}

/// Fit robust Doppler with quadratic soft pointing. Test convergence on the
/// true objective and the full IRLS model reduction (including contact offsets).
pub fn fit_robust_contacts(
    problem: &ContactBiasProblem,
    guess: &DynVector<f64>,
    loss: Loss,
    scale: f64,
    settings: &LmSettings<f64>,
) -> std::result::Result<RobustContactFit, FitError> {
    let mut point = initial_point(problem, guess, loss, scale, settings)?;
    for iteration in 0..settings.max_iter {
        let step = point.direction(&problem.map)?;
        if step.gradient_norm <= settings.grad_tol || step.step_norm <= settings.x_tol {
            return finish(point, step, iteration);
        }
        let tolerance = settings.f_tol * (1.0 + point.fit.objective_cost);
        let (next, converged) = line_search(problem, &point, &step, loss, scale, tolerance)?;
        if converged {
            let final_step = next.direction(&problem.map)?;
            return finish(next, final_step, iteration + 1);
        }
        point = next;
    }
    Err(FitError::Solver(OptimError::MaxIterations))
}

fn finish(
    mut point: Point,
    step: Direction,
    iterations: usize,
) -> std::result::Result<RobustContactFit, FitError> {
    parameter_covariance(&step.projected.jacobian).map_err(|_| KernelError::Singular)?;
    point.fit.iterations = iterations;
    Ok(point.fit)
}

fn initial_point(
    problem: &ContactBiasProblem,
    guess: &DynVector<f64>,
    loss: Loss,
    scale: f64,
    settings: &LmSettings<f64>,
) -> Result<Point> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(KernelError::InvalidInput(
            "f_scale must be finite and positive",
        ));
    }
    if guess.len() == 7 && guess[6] < 0.0 {
        return Err(KernelError::InvalidInput(
            "initial drag must be nonnegative",
        ));
    }
    lm::validate_settings(settings)?;
    let raw = problem.evaluate(guess)?;
    let biases = median_biases(&raw, &problem.map);
    Point::new(
        raw,
        DynVector::from_slice(guess.as_slice()),
        biases,
        &problem.map,
        loss,
        scale,
    )
}
