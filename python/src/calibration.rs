//! Orbit and station geometry adapters for the Python Doppler likelihood.

use pyo3::{exceptions::PyValueError, prelude::*};
use tychonic::{
    kernels::{
        GroundStation, PreparedGeometry, SPEED_OF_LIGHT, V3, propagate_sgp4_gcrf,
        range_rate_partial,
    },
    satkit::{Duration, Instant},
};

use crate::common::{instant, kernel_error, tle};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(shift_epochs, module)?)?;
    module.add_function(wrap_pyfunction!(tle_arc, module)?)?;
    module.add_function(wrap_pyfunction!(doppler_factors, module)?)?;
    Ok(())
}

#[pyfunction]
fn shift_epochs(epochs: Vec<String>, correction_s: f64) -> PyResult<Vec<String>> {
    let microseconds = (correction_s * 1e6).round();
    if !microseconds.is_finite()
        || microseconds <= i64::MIN as f64
        || microseconds >= i64::MAX as f64
    {
        return Err(PyValueError::new_err(
            "timestamp correction exceeds numeric range",
        ));
    }
    let correction = Duration::from_seconds(correction_s);
    epochs
        .iter()
        .map(|epoch| {
            instant(epoch)?
                .checked_add(correction)
                .filter(|shifted| *shifted != Instant::INVALID)
                .map(|shifted| shifted.as_rfc3339())
                .ok_or_else(|| PyValueError::new_err("corrected epoch exceeds numeric range"))
        })
        .collect()
}

#[pyfunction]
fn tle_arc(py: Python<'_>, source: &str, epochs: Vec<String>) -> PyResult<Vec<[f64; 6]>> {
    let mut source = tle(source)?;
    let epochs = epochs
        .iter()
        .map(|epoch| instant(epoch))
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        let states = propagate_sgp4_gcrf(&mut source, &epochs).map_err(kernel_error)?;
        Ok(states
            .iter()
            .map(|state| std::array::from_fn(|i| state[i]))
            .collect())
    })
}

#[pyfunction]
fn doppler_factors(
    py: Python<'_>,
    epochs: Vec<String>,
    station: (f64, f64, f64),
    states: Vec<[f64; 6]>,
) -> PyResult<Vec<f64>> {
    if states.len() != epochs.len() {
        return Err(PyValueError::new_err(
            "expected one reference state per epoch",
        ));
    }
    let epochs = epochs
        .iter()
        .map(|epoch| instant(epoch))
        .collect::<PyResult<Vec<_>>>()?;
    let station = GroundStation {
        lat_deg: station.0,
        lon_deg: station.1,
        alt_m: station.2,
    };
    py.detach(|| {
        let geometry =
            PreparedGeometry::new(&epochs, &vec![station; epochs.len()]).map_err(kernel_error)?;
        states
            .iter()
            .enumerate()
            .map(|(row, state)| {
                let station = geometry.row(row).ok_or_else(|| {
                    PyValueError::new_err("missing station geometry for reference state")
                })?;
                let position = V3::from_slice(&state[..3]);
                let velocity = V3::from_slice(&state[3..]);
                let (range_rate, _) = range_rate_partial(
                    &position,
                    &velocity,
                    station.position(),
                    station.velocity(),
                )
                .map_err(kernel_error)?;
                Ok(-range_rate / SPEED_OF_LIGHT)
            })
            .collect()
    })
}
