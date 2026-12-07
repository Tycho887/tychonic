use super::{
    MeeFitError, MeeFitOptions, MeeFitResult,
    problem::{Bias, Problem},
};
use crate::{
    kernels::{Evaluation, KernelError},
    optim::{
        CovarianceError,
        covariance::{normalize_columns, physical_covariance},
    },
};
use numeris::{DynVector, dynmatrix::DynSvd};

struct LinearStep {
    step: DynVector<f64>,
    projected_norm: f64,
    svd: DynSvd<f64>,
    rank: usize,
    permutation: Vec<usize>,
    inverse_norms: Vec<f64>,
}

impl LinearStep {
    fn new(evaluation: &Evaluation, rcond: f64) -> Result<Self, MeeFitError> {
        let (normalized, inverse_norms) = normalize_columns(&evaluation.jacobian)?;
        let qr = normalized.qr_col_pivot();
        let svd = qr
            .r()
            .svd()
            .map_err(|_| CovarianceError::Numerical("MEE SVD failed"))?;
        let s = svd.singular_values();
        if !s.iter().all(|v| v.is_finite()) {
            return Err(CovarianceError::Numerical("nonfinite MEE singular values").into());
        }
        let rank = s.iter().take_while(|&&v| v > rcond * s[0]).count();
        // Q is thin. Include only the real observations (wide systems were zero-padded).
        let q = qr.q();
        let qtr = DynVector::from_fn(q.ncols(), |j| {
            q.col_slice(j)
                .iter()
                .zip(evaluation.residual.as_slice())
                .map(|(q, r)| q * r)
                .sum::<f64>()
        });
        let projected = DynVector::from_fn(rank, |k| {
            (0..qtr.len())
                .map(|i| svd.u()[(i, k)] * qtr[i])
                .sum::<f64>()
        });
        let projected_norm = projected
            .as_slice()
            .iter()
            .fold(0.0_f64, |norm, r| norm.hypot(*r));
        let permutation = qr.permutation().to_vec();
        let mut step = DynVector::zeros(s.len());
        for (j, &original) in permutation.iter().enumerate() {
            let scaled: f64 = (0..rank)
                .map(|k| svd.vt()[(k, j)] * (projected[k] / s[k]))
                .sum();
            step[original] = -scaled * inverse_norms[original];
        }
        if !step.as_slice().iter().all(|x| x.is_finite()) || !projected_norm.is_finite() {
            return Err(CovarianceError::Numerical("nonfinite MEE step").into());
        }
        Ok(Self {
            step,
            projected_norm,
            svd,
            rank,
            permutation,
            inverse_norms,
        })
    }

    fn result(
        self,
        problem: Problem<'_>,
        x: &DynVector<f64>,
        iterations: usize,
        rss: f64,
    ) -> Result<MeeFitResult, MeeFitError> {
        let covariance = (self.rank == self.step.len())
            .then(|| physical_covariance(&self.svd, &self.permutation, &self.inverse_norms))
            .transpose()?;
        let mut parameter_names: Vec<_> =
            problem.active.iter().map(|e| e.name().to_owned()).collect();
        let mut contact_bias_hz = std::collections::BTreeMap::new();
        for (&id, &bias) in &problem.biases {
            contact_bias_hz.insert(id, bias.value(x.as_slice()));
            if matches!(bias, Bias::Free(_)) {
                parameter_names.push(format!("bias_hz:{id}"));
            }
        }
        let orbit = problem.orbit(x);
        Ok(MeeFitResult {
            corrected_omm: problem.elements.finish(orbit)?,
            parameter_names,
            contact_bias_hz,
            whitened_rss: rss,
            iterations,
            rank: self.rank,
            singular_values: self.svd.singular_values().to_vec(),
            covariance,
        })
    }
}

fn improve(
    problem: &mut Problem<'_>,
    x: &DynVector<f64>,
    step: &DynVector<f64>,
    rss: f64,
) -> Result<DynVector<f64>, MeeFitError> {
    let mut fraction = 1.0;
    for _ in 0..32 {
        let trial = DynVector::from_fn(x.len(), |i| x[i] + fraction * step[i]);
        match problem.evaluate(&trial, false) {
            Ok(evaluation) if evaluation.rss() < rss => return Ok(trial),
            Ok(_)
            | Err(
                KernelError::InvalidInput(_)
                | KernelError::Tle(_)
                | KernelError::Numerical(_)
                | KernelError::UndefinedAzimuth
                | KernelError::ZeroRange,
            ) => fraction *= 0.5,
            Err(e) => return Err(e.into()),
        }
    }
    Err(MeeFitError::NoConvergence(
        "line search found no improving step",
    ))
}

pub(super) fn fit(
    mut problem: Problem<'_>,
    options: &MeeFitOptions,
) -> Result<MeeFitResult, MeeFitError> {
    let mut x = problem.initial();
    for iteration in 0..=options.max_iterations {
        let evaluation = problem.evaluate(&x, true)?;
        let rss = evaluation.rss();
        if !rss.is_finite() {
            return Err(KernelError::Numerical("nonfinite MEE objective").into());
        }
        let linear = LinearStep::new(&evaluation, options.rcond)?;
        // Squared projection is the greatest predicted decrease in whitened RSS.
        // Allow a relative cost floor of 1e-10 for noisy data and an absolute
        // residual norm floor of 1e-8 at a nearly exact fit.
        if linear.projected_norm <= 1e-8 + 1e-5 * rss.sqrt() {
            return linear.result(problem, &x, iteration, rss);
        }
        if iteration == options.max_iterations {
            break;
        }
        x = improve(&mut problem, &x, &linear.step, rss)?;
    }
    Err(MeeFitError::NoConvergence("iteration limit reached"))
}
