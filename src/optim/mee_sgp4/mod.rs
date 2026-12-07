//! Weighted SGP4 mean-element correction with per-contact frequency biases.
//! Use calibrated Doppler and optional azimuth/elevation batches from [`crate::measurements`].
mod elements;
mod problem;
mod solve;

use crate::{
    kernels::{KernelError, PreparedBatch},
    optim::{ContactId, CovarianceError},
};
pub use elements::MeeElement;
use numeris::DynMatrix;
use satkit::omm::OMM;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

#[derive(Debug)]
pub struct MeeFitOptions {
    /// Distinct coordinates, in the requested fit and covariance order.
    pub active_elements: Vec<MeeElement>,
    /// Calibrated additive offsets in Hz. Every other Doppler contact is fitted.
    pub fixed_bias_hz: BTreeMap<ContactId, f64>,
    /// Relative singular value cutoff of the column-normalized, whitened Jacobian.
    pub rcond: f64,
    pub max_iterations: usize,
}

impl Default for MeeFitOptions {
    fn default() -> Self {
        Self {
            active_elements: vec![MeeElement::N, MeeElement::L],
            fixed_bias_hz: BTreeMap::new(),
            rcond: 1e-8,
            max_iterations: 50,
        }
    }
}

impl MeeFitOptions {
    fn validate(&self) -> Result<(), KernelError> {
        let unique: BTreeSet<_> = self.active_elements.iter().collect();
        if unique.is_empty() || unique.len() != self.active_elements.len() {
            return Err(KernelError::InvalidInput(
                "select a nonempty set of distinct MEE coordinates",
            ));
        }
        if !(0.0 < self.rcond && self.rcond < 1.0) || self.max_iterations == 0 {
            return Err(KernelError::InvalidInput(
                "require 0 < rcond < 1 and positive iteration limit",
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct MeeFitResult {
    /// Full-precision mean elements at the seed epoch. Export with `to_tle().to_2line()`.
    pub corrected_omm: OMM,
    pub contact_bias_hz: BTreeMap<ContactId, f64>,
    pub whitened_rss: f64,
    pub iterations: usize,
    /// Orbital coordinates followed by free biases in contact UUID order.
    pub parameter_names: Vec<String>,
    pub singular_values: Vec<f64>,
    pub rank: usize,
    /// Absolute covariance in physical parameter units, available at full rank.
    pub covariance: Option<DynMatrix<f64>>,
}

#[derive(Debug)]
pub enum MeeFitError {
    Model(KernelError),
    LinearAlgebra(CovarianceError),
    NoConvergence(&'static str),
}

impl fmt::Display for MeeFitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(e) => e.fmt(f),
            Self::LinearAlgebra(e) => e.fmt(f),
            Self::NoConvergence(reason) => write!(f, "MEE solver did not converge: {reason}"),
        }
    }
}
impl std::error::Error for MeeFitError {}
impl From<KernelError> for MeeFitError {
    fn from(e: KernelError) -> Self {
        Self::Model(e)
    }
}
impl From<CovarianceError> for MeeFitError {
    fn from(e: CovarianceError) -> Self {
        Self::LinearAlgebra(e)
    }
}

/// Fit a TLE (by reference) or owned OMM. Pass one contact ID per calibrated batch.
/// Batches may share contacts and epochs. Angle-only batches supplement Doppler.
/// The returned rank compares with `parameter_names.len()`, including free biases.
///
/// ```no_run
/// use tychonic::{kernels::PreparedBatch, optim::{ContactId, mee_sgp4::*}, satkit::TLE};
/// fn update(seed: &TLE, pass: &PreparedBatch<'_>) -> Result<MeeFitResult, MeeFitError> {
///     fit_mee_sgp4(seed, &[(ContactId::new(1), pass)], &MeeFitOptions::default())
/// }
/// ```
pub fn fit_mee_sgp4(
    seed: impl Into<OMM>,
    batches: &[(ContactId, &PreparedBatch<'_>)],
    options: &MeeFitOptions,
) -> Result<MeeFitResult, MeeFitError> {
    options.validate()?;
    let problem = problem::Problem::new(elements::Elements::new(seed.into())?, batches, options)?;
    solve::fit(problem, options)
}

#[cfg(test)]
mod tests {
    use super::{elements::Elements, problem::Problem, *};
    use crate::{
        kernels::{
            GroundStation, PreparedGeometry, SPEED_OF_LIGHT, V3, V6, r_of, v6_from, wrap_pi,
        },
        measurements::{self, Observable},
    };
    use numeris::{DynMatrix, DynVector};
    use satkit::{Duration, Frame, ITRFCoord, Instant, TLE, frametransform, sgp4::sgp4};
    use std::f64::consts::TAU;

    fn truth() -> TLE {
        TLE::load_2line(
            "1 25544U 98067A   24356.58519896  .00014389  00000-0  25222-3 0  9992",
            "2 25544  51.6403 106.8969 0007877   6.1421 113.2479 15.50801739487617",
        )
        .unwrap()
    }

    fn state(tle: &mut TLE, t: Instant) -> V6 {
        let out = sgp4(tle, &[t]).unwrap();
        let (r, v) = frametransform::transform_state(
            Frame::TEME,
            Frame::GCRF,
            &t,
            &V3::from_slice(out.pos.col_slice(0)),
            &V3::from_slice(out.vel.col_slice(0)),
        )
        .unwrap();
        v6_from(&r, &v)
    }

    const CARRIER: f64 = 2.23e9;

    fn pass(center_s: f64, bias: f64, joint: bool, count: usize) -> PreparedBatch<'static> {
        let mut tle = truth();
        let center = tle.epoch + Duration::from_seconds(center_s);
        let itrf =
            frametransform::qitrf2gcrf_approx(&center).conjugate() * r_of(&state(&mut tle, center));
        let (lat, lon, _) = ITRFCoord::from_vector(&itrf).to_geodetic_rad();
        // The pass crosses north. Encode measured azimuth on [0, 2π).
        let station = GroundStation {
            lat_deg: lat.to_degrees() - 2.0,
            lon_deg: lon.to_degrees(),
            alt_m: 0.0,
        };
        let times: Vec<_> = (0..count)
            .map(|j| center + Duration::from_seconds(20.0 * (j as f64 - 8.0)))
            .collect();
        let geometry = PreparedGeometry::new(&times, &vec![station; count]).unwrap();
        let mut values = Vec::new();
        for (&time, g) in times.iter().zip(geometry.iter_rows()) {
            let s = state(&mut tle, time);
            let los = r_of(&s) - g.position();
            let rate = los.dot(&(crate::kernels::v_of(&s) - g.velocity())) / los.norm();
            let mut value = vec![-CARRIER * rate / SPEED_OF_LIGHT + bias];
            if joint {
                let enu = g.rotation().to_enu(&los);
                value.extend([
                    enu[0].atan2(enu[1]).rem_euclid(TAU),
                    enu[2].atan2(enu[0].hypot(enu[1])),
                ]);
            }
            values.push(value);
        }
        let mut models = vec![Observable::Doppler {
            carrier_hz: CARRIER,
            offset_hz: 0.0,
        }];
        let lower = if joint {
            models.push(Observable::AzimuthElevation);
            DynMatrix::from_rows(
                3,
                3,
                &[2.0, 0.0, 0.0, 0.001, 0.003, 0.0, -0.0002, 0.0005, 0.002],
            )
        } else {
            DynMatrix::from_rows(1, 1, &[2.0])
        };
        let cov = &lower * lower.transpose();
        measurements::joint(geometry, models, values, vec![cov; count]).unwrap()
    }

    #[test]
    fn doppler_recovers_mean_elements_and_biases_and_predicts_held_out_hour() {
        let a = ContactId::new(1);
        let b = ContactId::new(2);
        let p1 = pass(1200., 24.25, false, 17);
        let p2 = pass(18300., -17., false, 17);
        let mut seed = truth();
        seed.mean_motion += 0.003;
        seed.mean_anomaly -= 0.24;
        let forecast = seed.epoch + Duration::from_seconds(18300. + 160. + 3600.);
        let target = state(&mut truth(), forecast);
        let initial_error = (r_of(&state(&mut seed, forecast)) - r_of(&target)).norm();
        assert!(initial_error > 1000.);
        for fixed in [BTreeMap::new(), BTreeMap::from([(a, 24.25)])] {
            let opts = MeeFitOptions {
                fixed_bias_hz: fixed,
                ..Default::default()
            };
            let fit = fit_mee_sgp4(&seed, &[(a, &p1), (b, &p2)], &opts).unwrap();
            assert!(fit.whitened_rss < 1e-12, "rss {}", fit.whitened_rss);
            assert_eq!(fit.rank, 4 - opts.fixed_bias_hz.len());
            assert!(fit.covariance.unwrap().cholesky().is_ok());
            assert!((fit.contact_bias_hz[&a] - 24.25).abs() < 1e-5);
            assert!((fit.contact_bias_hz[&b] + 17.).abs() < 1e-5);
            assert_eq!(fit.corrected_omm.epoch, seed.epoch);
            assert_eq!(fit.corrected_omm.eccentricity, seed.eccen);
            assert_eq!(fit.corrected_omm.raan, seed.raan);
            assert_eq!(fit.corrected_omm.inclination, seed.inclination);
            assert_eq!(fit.corrected_omm.bstar, Some(seed.bstar));
            assert_eq!(fit.corrected_omm.arg_of_pericenter, seed.arg_of_perigee);
            assert!((fit.corrected_omm.mean_motion - truth().mean_motion).abs() < 1e-9);
            let corrected = state(&mut fit.corrected_omm.to_tle(), forecast);
            assert!((r_of(&corrected) - r_of(&target)).norm() < 0.01);
        }
    }

    #[test]
    fn correlated_residual_and_all_columns_match_independent_differences() {
        let p1 = pass(800., 0., true, 17);
        let p2 = pass(86000., 0., true, 17);
        let opts = MeeFitOptions {
            active_elements: MeeElement::ALL.to_vec(),
            ..Default::default()
        };
        let mut problem = Problem::new(
            Elements::new(OMM::from_tle(&truth())).unwrap(),
            &[(ContactId::new(1), &p1), (ContactId::new(1), &p2)],
            &opts,
        )
        .unwrap();
        let mut x = problem.initial();
        x[7] = 2.0;
        let evaluation = problem.evaluate(&x, true).unwrap();
        // A 2 Hz residual gives [1, -1/3, 11/60] after the explicit triangular solve.
        let expected = [1.0, -1. / 3., 11. / 60.];
        for row in evaluation.residual.as_slice().chunks(3) {
            for (got, want) in row.iter().zip(expected) {
                assert!((got - want).abs() < 1e-8);
            }
        }
        for factor in [0.5, 2.0] {
            for k in 0..8 {
                let step = if k < 7 {
                    MeeElement::ALL[k].step(x[k], 1.) * factor
                } else {
                    1e-2
                };
                let mut trial =
                    |sign| {
                        let p = DynVector::from_fn(x.len(), |j| {
                            if j == k { x[j] + sign * step } else { x[j] }
                        });
                        problem.evaluate(&p, false).unwrap().residual
                    };
                let (plus, minus) = (trial(1.0), trial(-1.0));
                let mut max_delta: f64 = 0.;
                let mut max_column: f64 = 0.;
                for i in 0..plus.len() {
                    let fd = (plus[i] - minus[i]) / (2. * step);
                    max_column = max_column.max(fd.abs());
                    max_delta = max_delta.max((fd - evaluation.jacobian[(i, k)]).abs());
                }
                assert!(
                    max_delta < 5e-6 * max_column,
                    "column {k}, step {step}, relative error {}",
                    max_delta / max_column
                );
            }
        }
    }

    #[test]
    fn wide_system_returns_rank_flagged_estimate() {
        let p = pass(800., 2., false, 1);
        let fit = fit_mee_sgp4(&truth(), &[(ContactId::new(5), &p)], &Default::default()).unwrap();
        assert_eq!(fit.rank, 1);
        assert_eq!(fit.parameter_names.len(), 3);
        assert_eq!(fit.singular_values.len(), 3);
        assert!(fit.covariance.is_none());
        assert!(fit.whitened_rss < 1e-14);
    }

    #[test]
    fn bstar_at_seed_epoch_is_unobservable() {
        // The single reading is at center - 160 seconds, exactly the seed epoch.
        let pass = pass(160.0, 2.0, false, 1);
        let id = ContactId::new(1);
        let opts = MeeFitOptions {
            active_elements: vec![MeeElement::BStar],
            fixed_bias_hz: BTreeMap::from([(id, 0.0)]),
            ..Default::default()
        };
        let result = fit_mee_sgp4(&truth(), &[(id, &pass)], &opts).unwrap();
        assert_eq!(result.rank, 0);
        assert_eq!(result.singular_values, [0.0]);
        assert!(result.covariance.is_none());
        assert!((result.whitened_rss - 1.0).abs() < 1e-8);
        assert_eq!(result.corrected_omm.bstar, Some(truth().bstar));
    }

    #[test]
    fn coordinate_round_trip_and_longitude_wrap_at_degenerate_elements() {
        for (ecc, inc) in [(0., 0.), (1e-9, 0.), (0., 87.), (0.07, 98.2)] {
            let mut seed = OMM::from_tle(&truth());
            seed.eccentricity = ecc;
            seed.inclination = inc;
            seed.mean_anomaly = (359.999 - seed.raan - seed.arg_of_pericenter).rem_euclid(360.);
            let mut model = Elements::new(seed).unwrap();
            let mut x = model.initial;
            x[5] += 0.001;
            model.apply(x).unwrap();
            let updated = OMM::from_tle(&model.message.to_tle());
            assert_eq!(updated.inclination, inc);
            assert_eq!(updated.eccentricity, ecc);
            let roundtrip = Elements::new(updated).unwrap().initial;
            assert_eq!(roundtrip[..5], x[..5]);
            assert!(wrap_pi(roundtrip[5] - x[5]).abs() < 1e-14);
            x[1..5].copy_from_slice(&[-0.002, 0.001, -0.5, 0.4]);
            let roundtrip = Elements::new(model.finish(x).unwrap()).unwrap().initial;
            for j in 0..7 {
                assert!(wrap_pi(roundtrip[j] - x[j]).abs() < 1e-14);
            }
        }
        let mut invalid = OMM::from_tle(&truth());
        invalid.inclination = 180.;
        assert!(Elements::new(invalid).is_err());
    }
}
