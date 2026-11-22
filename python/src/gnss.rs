use crate::common::{instant, kernel_error};
use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::{exceptions::PyValueError, prelude::*};
use tychonic::{
    measurements::{FixFrame, GnssBatch},
    numeris::{DynMatrix, DynVector},
    satkit::Instant,
};

#[pyclass]
pub struct NativeGnssBatch {
    pub inner: GnssBatch,
}

#[pymethods]
impl NativeGnssBatch {
    #[new]
    fn new(
        py: Python<'_>,
        times: Vec<String>,
        frame: &str,
        values: PyReadonlyArray2<'_, f64>,
        covariance: PyReadonlyArray3<'_, f64>,
    ) -> PyResult<Self> {
        let times = times
            .iter()
            .map(|t| instant(t))
            .collect::<PyResult<Vec<_>>>()?;
        let frame = match frame {
            "ITRF" => FixFrame::Itrf,
            "GCRF" => FixFrame::Gcrf,
            _ => return Err(PyValueError::new_err("GNSS frame must be GCRF or ITRF")),
        };
        let v = values.as_array();
        let p = covariance.as_array();
        let (n, m) = v.dim();
        if p.dim() != (n, m, m) || !matches!(m, 3 | 6) {
            return Err(PyValueError::new_err(
                "GNSS values and covariance dimensions",
            ));
        }
        let values = v
            .rows()
            .into_iter()
            .map(|row| DynVector::from_vec(row.to_vec()))
            .collect();
        let covariances = (0..n)
            .map(|k| DynMatrix::from_fn(m, m, |i, j| p[[k, i, j]]))
            .collect();
        py.detach(|| GnssBatch::new(times, values, covariances, frame))
            .map(|inner| Self { inner })
            .map_err(kernel_error)
    }

    fn values_gcrf(&self) -> Vec<Vec<f64>> {
        self.inner.values().map(|v| v.as_slice().to_vec()).collect()
    }
}

#[pyfunction]
pub fn gps_epoch(week: i32, seconds: f64) -> PyResult<String> {
    if week < 0 || !(0.0..604800.0).contains(&seconds) {
        return Err(PyValueError::new_err(
            "invalid full GPS week or seconds of week",
        ));
    }
    let epoch = Instant::from_gps_week_and_second(week, seconds);
    if epoch.as_datetime().0 > 9999 {
        return Err(PyValueError::new_err(
            "GPS epoch exceeds the RFC 3339 year range",
        ));
    }
    Ok(epoch.as_rfc3339())
}
