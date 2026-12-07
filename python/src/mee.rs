//! Element-native batch fit adapters.
use crate::{
    common::{NumericalError, SolverError, kernel_error, omm, tle},
    measurement::NativeBatch,
    solve::{rows, serialize_tle},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;
use tychonic::{
    optim::{
        ContactId,
        mee_sgp4::{self, MeeElement, MeeFitError, MeeFitOptions},
    },
    satkit::omm::OMM,
};

type ResultFields = (
    String,
    BTreeMap<String, f64>,
    f64,
    usize,
    Vec<String>,
    Vec<f64>,
    usize,
    Option<Vec<Vec<f64>>>,
);

fn options(
    active_elements: Vec<String>,
    fixed_bias_hz: BTreeMap<String, f64>,
    rcond: f64,
    max_iterations: usize,
) -> PyResult<MeeFitOptions> {
    Ok(MeeFitOptions {
        active_elements: active_elements
            .iter()
            .map(|name| {
                MeeElement::ALL
                    .into_iter()
                    .find(|e| e.name() == name)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown MEE coordinate {name}")))
            })
            .collect::<PyResult<_>>()?,
        fixed_bias_hz: fixed_bias_hz
            .into_iter()
            .map(|(id, hz)| Ok((ContactId::parse(&id).map_err(kernel_error)?, hz)))
            .collect::<PyResult<_>>()?,
        rcond,
        max_iterations,
    })
}

fn fit_error(error: MeeFitError) -> PyErr {
    match error {
        MeeFitError::Model(e) => kernel_error(e),
        MeeFitError::LinearAlgebra(e) => NumericalError::new_err(e.to_string()),
        MeeFitError::NoConvergence(_) => SolverError::new_err(error.to_string()),
    }
}

#[pyfunction]
pub fn fit_mee_sgp4(
    py: Python<'_>,
    batches: Vec<(String, PyRef<'_, NativeBatch>)>,
    seed: &str,
    active_elements: Vec<String>,
    fixed_bias_hz: BTreeMap<String, f64>,
    rcond: f64,
    max_iterations: usize,
) -> PyResult<ResultFields> {
    let seed = if seed.starts_with('{') {
        omm(seed)?
    } else {
        OMM::from_tle(&tle(seed)?)
    };
    let batches = batches
        .iter()
        .map(|(id, b)| Ok((ContactId::parse(id).map_err(kernel_error)?, &b.inner)))
        .collect::<PyResult<Vec<_>>>()?;
    let options = options(active_elements, fixed_bias_hz, rcond, max_iterations)?;
    let fit = py
        .detach(|| mee_sgp4::fit_mee_sgp4(seed, &batches, &options))
        .map_err(fit_error)?;
    Ok((
        serde_json::to_string(&fit.corrected_omm)
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
        fit.contact_bias_hz
            .into_iter()
            .map(|(id, hz)| (id.to_string(), hz))
            .collect(),
        fit.whitened_rss,
        fit.iterations,
        fit.parameter_names,
        fit.singular_values,
        fit.rank,
        fit.covariance.as_ref().map(rows),
    ))
}

#[pyfunction]
pub fn omm_to_tle(record: &str) -> PyResult<[String; 2]> {
    serialize_tle(&omm(record)?)
}
