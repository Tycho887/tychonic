//! Mean equinoctial coordinates of the SGP4 element set at its original epoch.
use crate::kernels::{KernelError, Result};
use satkit::{Instant, omm::OMM};
use std::f64::consts::TAU;

/// ICSSA mean-motion and mean-longitude convention. BStar is in inverse Earth radii.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MeeElement {
    N,
    F,
    G,
    H,
    K,
    L,
    BStar,
}

impl MeeElement {
    pub const ALL: [Self; 7] = [
        Self::N,
        Self::F,
        Self::G,
        Self::H,
        Self::K,
        Self::L,
        Self::BStar,
    ];

    pub fn name(self) -> &'static str {
        ["n", "f", "g", "h", "k", "L", "bstar"][self as usize]
    }

    pub(super) fn step(self, value: f64, span_days: f64) -> f64 {
        match self {
            // Bound accumulated phase perturbation on long arcs.
            Self::N => (1e-6 * value).min(1e-5 / span_days.max(1.0)),
            Self::BStar => 1e-5 * value.abs().max(1.0),
            Self::L => 1e-6,
            _ => 1e-6 * value.abs().max(1.0),
        }
    }
}

pub(super) struct Elements {
    pub message: OMM,
    // Keep seed conventions exactly when the corresponding MEE vector is locked
    // or its direction is undefined. The message itself is reused for each trial.
    eccentricity: f64,
    inclination: f64,
    node: f64,
    argument: f64,
    anomaly: f64,
    bstar: Option<f64>,
    pub initial: [f64; 7],
}

impl Elements {
    pub fn new(mut seed: OMM) -> Result<Self> {
        if seed.epoch == Instant::INVALID {
            return Err(KernelError::InvalidInput("invalid SGP4 seed epoch"));
        }
        if !(0.0..180.0).contains(&seed.inclination) || !(0.0..1.0).contains(&seed.eccentricity) {
            return Err(KernelError::InvalidInput(
                "MEE requires 0 <= i < 180 degrees and 0 <= e < 1",
            ));
        }
        let node = seed.raan.to_radians();
        let peri = node + seed.arg_of_pericenter.to_radians();
        let half_tan = (0.5 * seed.inclination.to_radians()).tan();
        let initial = [
            seed.mean_motion,
            seed.eccentricity * peri.cos(),
            seed.eccentricity * peri.sin(),
            half_tan * node.cos(),
            half_tan * node.sin(),
            (peri + seed.mean_anomaly.to_radians()).rem_euclid(TAU),
            seed.bstar.unwrap_or(0.0),
        ];
        if initial[0] <= 0.0 || !initial.iter().all(|x| x.is_finite()) {
            return Err(KernelError::InvalidInput("invalid SGP4 mean elements"));
        }
        remove_seed_products(&mut seed);
        Ok(Self {
            eccentricity: seed.eccentricity,
            inclination: seed.inclination,
            node: seed.raan,
            argument: seed.arg_of_pericenter,
            anomaly: seed.mean_anomaly,
            bstar: seed.bstar,
            message: seed,
            initial,
        })
    }

    fn plane(&self, h: f64, k: f64) -> Result<(f64, f64)> {
        if [h, k] == self.initial[3..5] {
            return Ok((self.inclination, self.node));
        }
        let inclination = 2.0 * h.hypot(k).atan().to_degrees();
        if inclination >= 180.0 {
            return Err(KernelError::InvalidInput(
                "singular retrograde MEE inclination",
            ));
        }
        let node = if inclination == 0.0 {
            self.node
        } else {
            k.atan2(h).to_degrees().rem_euclid(360.0)
        };
        Ok((inclination, node))
    }

    fn eccentricity_and_peri_delta(&self, f: f64, g: f64) -> (f64, f64) {
        if [f, g] == self.initial[1..3] {
            return (self.eccentricity, 0.0);
        }
        let e = f.hypot(g);
        let delta = if e == 0.0 {
            0.0
        } else {
            g.atan2(f).to_degrees() - (self.node + self.argument)
        };
        (e, delta)
    }

    pub fn apply(&mut self, x: [f64; 7]) -> Result<()> {
        let [n, f, g, h, k, longitude, bstar] = x;
        if !x.iter().all(|v| v.is_finite()) || n <= 0.0 || f.hypot(g) >= 1.0 {
            return Err(KernelError::InvalidInput(
                "SGP4 trial outside elliptic domain",
            ));
        }
        let (inc, node) = self.plane(h, k)?;
        let (ecc, peri_delta) = self.eccentricity_and_peri_delta(f, g);
        let omm = &mut self.message;
        omm.reset_cache();
        omm.mean_motion = n;
        omm.bstar = if bstar == self.initial[6] {
            self.bstar
        } else {
            Some(bstar)
        };
        omm.eccentricity = ecc;
        omm.inclination = inc;
        omm.raan = node;
        omm.arg_of_pericenter = shift_degrees(self.argument, peri_delta - (node - self.node));
        omm.mean_anomaly = shift_degrees(
            self.anomaly,
            (longitude - self.initial[5]).to_degrees() - peri_delta,
        );
        Ok(())
    }

    pub fn finish(mut self, x: [f64; 7]) -> Result<OMM> {
        self.apply(x)?;
        Ok(self.message)
    }
}

fn shift_degrees(seed: f64, delta: f64) -> f64 {
    if delta == 0.0 {
        seed
    } else {
        (seed + delta).rem_euclid(360.0)
    }
}

// Catalogue products and Cartesian covariance attached to the input orbit do
// not describe a fit in the active mean-element and contact-bias coordinates.
fn remove_seed_products(seed: &mut OMM) {
    for key in [
        "TLE_LINE1",
        "TLE_LINE2",
        "SEMIMAJOR_AXIS",
        "PERIOD",
        "APOAPSIS",
        "PERIAPSIS",
        "COV_REF_FRAME",
        "COV_EPOCH",
    ] {
        seed.extra_fields.remove(key);
    }
    let axes = ["X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT"];
    for (i, axis) in axes.iter().enumerate() {
        for &other in &axes[..=i] {
            seed.extra_fields.remove(&format!("C{axis}_{other}"));
        }
    }
}
