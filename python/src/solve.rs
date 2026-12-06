//! Calibrated batch fitting and deterministic ephemeris export.
use crate::{
    common::*, config::NativePropagation, gnss::NativeGnssBatch, measurement::NativeBatch,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use tychonic::{
    kernels::initial_state_from_tle,
    numeris::{DynMatrix, DynVector, optim::LmSettings},
    optim::{self, CovarianceFitError, ODProblem},
    satkit::{Instant, TLE, omm::OMM},
};

pub(crate) type Rows = Vec<Vec<f64>>;
pub(crate) fn rows(m: &DynMatrix<f64>) -> Rows {
    (0..m.nrows())
        .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect())
        .collect()
}

pub(crate) fn covariance_error(error: CovarianceFitError) -> PyErr {
    match error {
        CovarianceFitError::Fit(e) => fit_error(e),
        CovarianceFitError::Covariance(optim::CovarianceError::RankDeficient {
            rank,
            parameters,
        }) => RankFailure::new_err((rank, parameters)),
        CovarianceFitError::Covariance(e) => CovarianceFailure::new_err(e.to_string()),
    }
}

type Fit = (
    Vec<f64>,
    Option<Rows>,
    f64,
    usize,
    Option<usize>,
    Option<String>,
    String,
);
pub(crate) type LmTolerances = (Option<f64>, Option<f64>, Option<f64>);

pub(crate) fn lm_settings(iterations: Option<usize>, tolerances: LmTolerances) -> LmSettings<f64> {
    let defaults = LmSettings::default();
    LmSettings {
        max_iter: iterations.unwrap_or(defaults.max_iter),
        grad_tol: tolerances.0.unwrap_or(defaults.grad_tol),
        x_tol: tolerances.1.unwrap_or(defaults.x_tol),
        f_tol: tolerances.2.unwrap_or(defaults.f_tol),
        ..defaults
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(batches, config, guess, covariance, options, prior=None, gnss=None))]
pub fn calibrated(
    py: Python<'_>,
    batches: Vec<PyRef<'_, NativeBatch>>,
    config: &NativePropagation,
    guess: Vec<f64>,
    covariance: bool,
    options: (Option<usize>, Option<f64>, Option<f64>, Option<f64>),
    prior: Option<(Vec<f64>, Rows)>,
    gnss: Option<&NativeGnssBatch>,
) -> PyResult<Fit> {
    let config = config.build()?;
    let batches: Vec<_> = batches.iter().map(|b| &**b).collect();
    py.detach(move || {
        let batches = batches
            .into_iter()
            .map(NativeBatch::borrow_batch)
            .collect::<PyResult<Vec<_>>>()?;
        let problem = match gnss {
            Some(fixes) if batches.is_empty() => ODProblem::from_gnss(config, &fixes.inner),
            Some(_) => {
                return Err(PyValueError::new_err(
                    "GNSS batch fitting requires GNSS-only data",
                ));
            }
            None => ODProblem::new(config, batches),
        }
        .map_err(kernel_error)?;
        let problem = add_fit_prior(problem, prior)?;
        // GNSS measures the propagated Cartesian coordinates directly. Below
        // this relative cost change, adaptive propagation can dominate the RSS
        // improvement even with metre-level fix noise.
        let cost_tolerance = options.3.or(gnss.map(|_| 1e-8));
        let settings = lm_settings(options.0, (options.1, options.2, cost_tolerance));
        let guess = DynVector::from_vec(guess);
        solve_calibrated(&problem, &guess, &settings, covariance)
    })
}

fn add_fit_prior(
    problem: ODProblem<'_>,
    prior: Option<(Vec<f64>, Rows)>,
) -> PyResult<ODProblem<'_>> {
    let Some((mean, p)) = prior else {
        return Ok(problem);
    };
    let (mean, covariance) = prior_parameters(mean, p)?;
    problem.with_prior(mean, &covariance).map_err(kernel_error)
}

pub(crate) fn prior_parameters(
    mean: Vec<f64>,
    p: Rows,
) -> PyResult<(DynVector<f64>, DynMatrix<f64>)> {
    let n = mean.len();
    if p.len() != n || p.iter().any(|r| r.len() != n) {
        return Err(PyValueError::new_err("prior covariance dimensions"));
    }
    Ok((
        DynVector::from_vec(mean),
        DynMatrix::from_fn(n, n, |i, j| p[i][j]),
    ))
}

fn solve_calibrated(
    problem: &ODProblem<'_>,
    guess: &DynVector<f64>,
    settings: &LmSettings<f64>,
    covariance: bool,
) -> PyResult<Fit> {
    let epoch = problem
        .timestamps()
        .last()
        .ok_or_else(|| PyValueError::new_err("empty observations"))?
        .as_rfc3339();
    if covariance {
        let fit = optim::fit_lm_with_covariance(problem, guess, None, settings)
            .map_err(covariance_error)?;
        Ok((
            fit.parameters.as_slice().to_vec(),
            Some(rows(&fit.covariance)),
            fit.rss,
            fit.iterations,
            Some(fit.rank),
            Some(if problem.uses_weighted_prior() {
                "gaussian_posterior".to_owned()
            } else {
                fit.covariance_method.to_string()
            }),
            epoch,
        ))
    } else {
        let fit = optim::fit_lm(problem, guess, None, settings).map_err(fit_error)?;
        Ok((
            fit.parameters.as_slice().to_vec(),
            None,
            fit.rss,
            fit.iterations,
            None,
            None,
            epoch,
        ))
    }
}

#[pyfunction]
pub fn tle_seed(py: Python<'_>, source: &str, at: &str) -> PyResult<(Vec<f64>, f64)> {
    let source = tle(source)?;
    let at = instant(at)?;
    py.detach(|| {
        Ok((
            initial_state_from_tle(&source, &at)
                .map_err(kernel_error)?
                .as_slice()
                .to_vec(),
            (at - source.epoch).as_days(),
        ))
    })
}

#[pyfunction]
#[pyo3(signature=(config,x,at,covariance=None))]
pub fn transport(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    at: &str,
    covariance: Option<Rows>,
) -> PyResult<(Vec<f64>, Option<Rows>)> {
    let time = instant(at)?;
    let n = x.len();
    let p = covariance
        .map(|p| {
            if p.len() != n || p.iter().any(|r| r.len() != n) {
                return Err(PyValueError::new_err("transport covariance dimensions"));
            }
            Ok(DynMatrix::from_fn(n, n, |i, j| p[i][j]))
        })
        .transpose()?;
    py.detach(|| {
        let (state, covariance) = config
            .inner
            .transport(&DynVector::from_vec(x), p.as_ref(), time)
            .map_err(kernel_error)?;
        Ok((state.as_slice().to_vec(), covariance.as_ref().map(rows)))
    })
}

fn times(labels: Vec<String>) -> PyResult<Vec<Instant>> {
    labels.iter().map(|s| instant(s)).collect()
}
#[pyfunction]
pub fn arc(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    epochs: Vec<String>,
) -> PyResult<Vec<[f64; 6]>> {
    let epochs = times(epochs)?;
    py.detach(|| {
        let sample = config
            .inner
            .sample(&DynVector::from_vec(x), &epochs)
            .map_err(kernel_error)?;
        Ok(sample
            .states()
            .iter()
            .map(|v| std::array::from_fn(|i| v[i]))
            .collect())
    })
}
pub(crate) fn elements(tle: &TLE) -> PyResult<([String; 2], String)> {
    let lines = tle
        .to_2line()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let omm = serde_json::to_string(&OMM::from_tle(tle))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((lines, omm))
}
fn fit_mean_elements(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    epochs: Vec<String>,
) -> PyResult<TLE> {
    let epochs = times(epochs)?;
    py.detach(|| {
        let sample = config
            .inner
            .sample(&DynVector::from_vec(x), &epochs)
            .map_err(kernel_error)?;
        let states: Vec<_> = sample
            .states()
            .iter()
            .map(|v| std::array::from_fn(|i| v[i]))
            .collect();
        fit_sampled(&states, &epochs, config.inner.reference_epoch())
    })
}

fn fit_sampled(states: &[[f64; 6]], epochs: &[Instant], at: Instant) -> PyResult<TLE> {
    let (tle, result) = TLE::fit_from_states(states, epochs, at)
        .map_err(|e| SolverError::new_err(e.to_string()))?;
    if !result.best_norm.is_finite()
        || matches!(
            result.status,
            tychonic::satkit::tle::TleFitStatus::MaxIterations
                | tychonic::satkit::tle::TleFitStatus::DampingSaturated
        )
    {
        return Err(SolverError::new_err(format!(
            "mean-element fit failed: {} after {} iterations (residual norm {:.3e} m)",
            result.status, result.n_iter, result.best_norm
        )));
    }
    Ok(tle)
}

#[pyfunction]
pub fn mean_elements(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    epochs: Vec<String>,
) -> PyResult<([String; 2], String)> {
    elements(&fit_mean_elements(py, config, x, epochs)?)
}

fn identified_omm(tle: &TLE, catalog_id: Option<u32>, designator: Option<String>) -> OMM {
    let mut omm = OMM::from_tle(tle);
    if let Some(id) = catalog_id {
        omm.norad_cat_id = Some(id);
    }
    if let Some(id) = designator {
        omm.object_id = id;
    }
    omm
}

#[pyfunction]
#[pyo3(signature=(config, x, epochs, norad_catalog_id=None, international_designator=None))]
pub fn fitted_tle(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    epochs: Vec<String>,
    norad_catalog_id: Option<u32>,
    international_designator: Option<String>,
) -> PyResult<[String; 2]> {
    let fit = fit_mean_elements(py, config, x, epochs)?;
    let omm = identified_omm(&fit, norad_catalog_id, international_designator);
    serialize_tle(&omm)
}

fn serialize_tle(omm: &OMM) -> PyResult<[String; 2]> {
    let tle = omm.to_tle();
    // Satkit clears fields it cannot convert. A TLE must retain the supplied identity.
    if tle.intl_desig.len() > 8 || OMM::from_tle(&tle).object_id != omm.object_id {
        return Err(PyValueError::new_err(
            "international designator cannot be represented in a TLE",
        ));
    }
    if Some(tle.sat_num as u32) != omm.norad_cat_id {
        return Err(PyValueError::new_err(
            "NORAD catalog ID cannot be represented in a TLE",
        ));
    }
    tle.to_2line()
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature=(config, x, epochs, norad_catalog_id=None, international_designator=None))]
pub fn fitted_omm(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    epochs: Vec<String>,
    norad_catalog_id: Option<u32>,
    international_designator: Option<String>,
) -> PyResult<String> {
    let fit = fit_mean_elements(py, config, x, epochs)?;
    let omm = identified_omm(&fit, norad_catalog_id, international_designator);
    serde_json::to_string(&omm).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature=(states, epochs, at, product, catalog_id=None, designator=None))]
pub fn arc_elements(
    py: Python<'_>,
    states: Vec<[f64; 6]>,
    epochs: Vec<String>,
    at: &str,
    product: &str,
    catalog_id: Option<u32>,
    designator: Option<String>,
) -> PyResult<Vec<String>> {
    let epochs = times(epochs)?;
    let at = instant(at)?;
    let fit = py.detach(|| fit_sampled(&states, &epochs, at))?;
    let omm = identified_omm(&fit, catalog_id, designator);
    match product {
        "tle" => Ok(serialize_tle(&omm)?.to_vec()),
        "omm" => Ok(vec![
            serde_json::to_string(&omm).map_err(|e| PyValueError::new_err(e.to_string()))?,
        ]),
        _ => Err(PyValueError::new_err("unknown mean-element product")),
    }
}

type SampledArc = (Vec<[f64; 6]>, Vec<Rows>);

#[pyfunction]
pub fn arc_with_covariance(
    py: Python<'_>,
    config: &NativePropagation,
    x: Vec<f64>,
    epochs: Vec<String>,
    covariance: Rows,
) -> PyResult<SampledArc> {
    let epochs = times(epochs)?;
    let n = x.len();
    if covariance.len() != n
        || covariance
            .iter()
            .any(|r| r.len() != n || !r.iter().all(|v| v.is_finite()))
    {
        return Err(PyValueError::new_err(
            "invalid orbital parameter covariance",
        ));
    }
    let p = DynMatrix::from_fn(n, n, |i, j| covariance[i][j]);
    py.detach(|| {
        let sample = config
            .inner
            .sample(&DynVector::from_vec(x), &epochs)
            .map_err(kernel_error)?;
        let mut states = Vec::with_capacity(epochs.len());
        let mut covariances = Vec::with_capacity(epochs.len());
        for row in sample.iter_rows() {
            let f = DynMatrix::from_fn(6, n, |i, j| {
                if j < 6 {
                    row.stm[(i, j)]
                } else {
                    row.state_dcd.map_or(0.0, |d| d[i])
                }
            });
            let transported = &f * &p * f.transpose();
            states.push(std::array::from_fn(|i| row.state[i]));
            covariances.push(rows(&DynMatrix::from_fn(6, 6, |i, j| {
                (transported[(i, j)] + transported[(j, i)]) * 0.5
            })));
        }
        Ok((states, covariances))
    })
}
