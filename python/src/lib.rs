//! Python adapters; numerical algorithms remain in the independent Rust core.
#![forbid(unsafe_code)]

mod calibration;
mod common;
mod config;
mod gnss;
mod measurement;
mod mee;
mod mpc;
mod orbit;
mod profiles;
mod solve;
mod tca;

use pyo3::prelude::*;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("core_version", tychonic::VERSION)?;
    common::register(module)?;
    register_types(module)?;
    register_functions(module)
}

fn register_types(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<config::NativePropagation>()?;
    module.add_class::<measurement::NativeBatch>()?;
    module.add_class::<gnss::NativeGnssBatch>()?;
    module.add_class::<orbit::NativeOrbitEKF>()?;
    module.add_class::<tca::NativeTcaUKF>()?;
    module.add_class::<mpc::NativeBCMPC>()?;
    Ok(())
}

fn register_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    calibration::register(module)?;
    module.add_function(wrap_pyfunction!(mee::fit_mee_sgp4, module)?)?;
    module.add_function(wrap_pyfunction!(mee::omm_to_tle, module)?)?;
    module.add_function(wrap_pyfunction!(tca::fit_tle_correction, module)?)?;
    module.add_function(wrap_pyfunction!(tca::shifted_elements, module)?)?;
    module.add_function(wrap_pyfunction!(mpc::particles, module)?)?;
    module.add_function(wrap_pyfunction!(profiles::contacts, module)?)?;
    module.add_function(wrap_pyfunction!(profiles::passive, module)?)?;
    module.add_function(wrap_pyfunction!(solve::calibrated, module)?)?;
    module.add_function(wrap_pyfunction!(solve::transport, module)?)?;
    module.add_function(wrap_pyfunction!(solve::tle_seed, module)?)?;
    module.add_function(wrap_pyfunction!(solve::arc, module)?)?;
    module.add_function(wrap_pyfunction!(solve::arc_elements, module)?)?;
    module.add_function(wrap_pyfunction!(solve::arc_with_covariance, module)?)?;
    module.add_function(wrap_pyfunction!(gnss::gps_epoch, module)?)?;
    module.add_function(wrap_pyfunction!(solve::mean_elements, module)?)?;
    module.add_function(wrap_pyfunction!(solve::fitted_tle, module)?)?;
    module.add_function(wrap_pyfunction!(solve::fitted_omm, module)?)?;
    module.add_function(wrap_pyfunction!(orbit::fit_orbit, module)?)?;
    module.add_function(wrap_pyfunction!(orbit::white_acceleration_noise, module)?)?;
    module.add_function(wrap_pyfunction!(common::elapsed, module)?)?;
    module.add_function(wrap_pyfunction!(common::roundtrip_time, module)?)?;
    Ok(())
}
