//! Batch SGP4 epoch offset, linear offset rate and receiver Doppler bias.
use super::{CovarianceFitError, parameter_covariance, run_lm};
use crate::{
    estimate::{TcaState, tca_ukf::predict_measurement},
    kernels::{Evaluation, KernelError, M3, Result, SPEED_OF_LIGHT, StationGeometry, V3, wrap_pi},
    measurements::factor_covariance,
};
use numeris::{DynMatrix, DynVector, Matrix, optim::LmSettings};
use satkit::{Instant, TLE};

/// A simultaneous absolute Doppler (Hz), azimuth and elevation (rad) reading.
pub struct TleFitReading {
    epoch: Instant,
    station: StationGeometry,
    rate_scale: f64,
    observed: V3,
    lower: M3,
}

impl TleFitReading {
    /// Supply station geometry at the reading epoch and its full joint covariance.
    pub fn new(
        epoch: Instant,
        station: StationGeometry,
        carrier_hz: f64,
        observed: V3,
        covariance: &M3,
    ) -> Result<Self> {
        if epoch == Instant::INVALID
            || !carrier_hz.is_finite()
            || carrier_hz <= 0.0
            || !observed.as_slice().iter().all(|x| x.is_finite())
            || observed[2].abs() > std::f64::consts::FRAC_PI_2
        {
            return Err(KernelError::InvalidInput("invalid TLE fit reading"));
        }
        let factor = factor_covariance(&DynMatrix::from_fn(3, 3, |i, j| covariance[(i, j)]), 3)?;
        Ok(Self {
            epoch,
            station,
            rate_scale: -carrier_hz / SPEED_OF_LIGHT,
            observed,
            lower: M3::from_fn(|i, j| factor.l()[(i, j)]),
        })
    }

    fn evaluate(
        &self,
        tle: &TLE,
        offset: f64,
        bias: f64,
        elapsed: f64,
    ) -> Result<Matrix<f64, 3, 4>> {
        let predict = |shift| {
            predict_measurement(
                tle,
                &TcaState::from_array([shift, 0.0]),
                &self.station,
                self.epoch,
                self.rate_scale,
            )
        };
        // Satkit quantizes element epochs to microseconds. A 10 ms stencil
        // resolves the slope while remaining local on an orbital timescale.
        const STEP: f64 = 0.01;
        let mut slope = predict(offset + STEP)? - predict(offset - STEP)?;
        slope[1] = wrap_pi(slope[1]);
        slope /= 2.0 * STEP;
        let mut residual = predict(offset)? - self.observed;
        residual[0] += bias;
        residual[1] = wrap_pi(residual[1]);

        // Chain the local SGP4 derivative through offset + rate * elapsed.
        // Solve L X = [residual, Jacobian] for this reading's full covariance.
        let mut block = Matrix::from_fn(|i, j| {
            [residual[i], slope[i], slope[i] * elapsed, f64::from(i == 0)][j]
        });
        for i in 0..3 {
            for j in 0..4 {
                let previous: f64 = (0..i).map(|k| self.lower[(i, k)] * block[(k, j)]).sum();
                block[(i, j)] = (block[(i, j)] - previous) / self.lower[(i, i)];
            }
        }
        Ok(block)
    }
}

/// Fit from zero correction. The returned state and absolute covariance use
/// [offset (s) at reference_epoch, rate (s/s), additive Doppler bias (Hz)].
pub fn fit_tle_correction(
    tle: &TLE,
    reference_epoch: Instant,
    readings: &[TleFitReading],
) -> std::result::Result<(V3, M3), CovarianceFitError> {
    if reference_epoch == Instant::INVALID {
        return Err(KernelError::InvalidInput("invalid correction reference epoch").into());
    }
    let first = readings
        .iter()
        .map(|r| r.epoch)
        .min()
        .ok_or(KernelError::InvalidInput("empty TLE fit"))?;
    let span = readings
        .iter()
        .map(|r| (r.epoch - first).as_seconds())
        .fold(0.0, f64::max);
    let evaluate = |x: &DynVector<f64>, output: &mut Evaluation| {
        output.resize(3 * readings.len(), 3)?;
        for (i, reading) in readings.iter().enumerate() {
            let dt = (reading.epoch - first).as_seconds();
            let block = reading.evaluate(tle, x[0] + x[1] * dt, x[2], dt)?;
            for j in 0..3 {
                output.residual[3 * i + j] = block[(j, 0)];
                for k in 0..3 {
                    output.jacobian[(3 * i + j, k)] = block[(j, k + 1)];
                }
            }
        }
        Ok(())
    };
    let guess = DynVector::zeros(3);
    if span == 0.0 {
        let mut evaluation = Evaluation::default();
        evaluate(&guess, &mut evaluation)?;
        // The rate column is identically zero. Report the measured rank.
        parameter_covariance(&evaluation.jacobian)?;
    }
    let scales = [1.0, 1.0 / span, 1.0];
    // Sub-microsecond offset steps can produce exactly the same SGP4 epoch.
    // Stop once improvements in the whitened objective reach that noise floor.
    let settings = LmSettings {
        f_tol: 1e-6,
        x_tol: 1e-8,
        ..LmSettings::default()
    };
    let fit = run_lm(3, &guess, Some(&scales), &settings, evaluate)?;
    let cov = parameter_covariance(&fit.evaluation.jacobian)?.matrix;
    let covariance = M3::from_fn(|i, j| cov[(i, j)]);
    let mut transport = M3::eye();
    transport[(0, 1)] = (reference_epoch - first).as_seconds();
    let state = transport * V3::from_slice(fit.parameters.as_slice());
    Ok((state, transport * covariance * transport.transpose()))
}
