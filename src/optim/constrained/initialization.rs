//! A local initializer in the projected range-rate metric, with frozen cones.
use super::{
    ConstrainedRangeRateProblem, coordinate_basis,
    loss::{FitPoint, RateLoss},
};
use crate::kernels::{M7, Result, V7};
pub(super) struct Start {
    pub origin: V7,
    pub basis: M7,
    pub initial: [f64; 7],
    pub value: FitPoint,
    pub evaluations: usize,
}

impl Start {
    fn direction(&self) -> V7 {
        -(self.basis.transpose() * V7::from_slice(&self.value.objective.orbit_gradient))
    }
    fn improves(&self, candidate: &FitPoint) -> bool {
        candidate.objective.cost < self.value.objective.cost
            && candidate.orbit.pointing.worst_violation_rad
                <= self.value.orbit.pointing.worst_violation_rad
    }

    // The supplied scales express typical physical corrections. In a weak
    // direction an unconstrained Gauss–Newton step can be kilometres long.
    fn limited_step(&self, scales: &[f64; 7]) -> Option<V7> {
        let scaled = M7::from_fn(|i, k| self.basis[(i, k)] / scales[i]);
        let direction = self.direction();
        if (scaled * direction).norm() <= 5. {
            return Some(direction);
        }
        let metric = scaled.transpose() * scaled;
        let mut damping = 0.01;
        for _ in 0..18 {
            let step = (M7::eye() + metric * damping)
                .cholesky()
                .ok()?
                .solve(&direction);
            if (scaled * step).norm() <= 5. {
                return Some(step);
            }
            damping *= 10.;
        }
        None
    }

    fn recenter(
        &mut self,
        model: &ConstrainedRangeRateProblem,
        loss: &RateLoss<'_>,
        scales: &[f64; 7],
    ) {
        let Some(step) = self.limited_step(scales) else {
            return;
        };
        let trial = self.origin + self.basis * step;
        if trial[6] < 0. {
            return;
        }
        self.evaluations += 1;
        if let Ok((value, basis)) = linearize(model, loss, &trial, scales)
            && self.improves(&value)
        {
            self.origin = trial;
            self.value = value;
            self.basis = basis;
        }
    }
}

fn linearize(
    model: &ConstrainedRangeRateProblem,
    loss: &RateLoss<'_>,
    orbit: &V7,
    scales: &[f64; 7],
) -> Result<(FitPoint, M7)> {
    let point = model.projected_orbit(orbit)?;
    let basis = coordinate_basis(&point.rates.jacobian, scales)?;
    Ok((loss.initial_point(point)?, basis))
}

pub(super) fn prepare(
    model: &ConstrainedRangeRateProblem,
    loss: &RateLoss<'_>,
    scales: &[f64; 7],
) -> Result<Start> {
    let (value, basis) = linearize(model, loss, model.seed(), scales)?;
    let mut start = Start {
        origin: *model.seed(),
        basis,
        value,
        initial: [0.; 7],
        evaluations: 1,
    };
    let correction = basis * start.direction();
    let scaled_length = V7::from_fn(|i, _| correction[i] / scales[i]).norm();
    if scaled_length > 5. {
        // Refresh the local metric for up to three accepted short corrections.
        // Every evaluation uses the original station geometry and cone selection.
        for _ in 0..3 {
            let prior = start.origin;
            start.recenter(model, loss, scales);
            if prior == start.origin {
                break;
            }
        }
    }
    let Some(step) = start.limited_step(scales) else {
        return Ok(start);
    };
    let trial = start.origin + start.basis * step;
    if step.norm() > 0. && trial[6] >= 0. {
        start.evaluations += 1;
        if let Ok(candidate) = model
            .projected_orbit(&trial)
            .and_then(|orbit| loss.initial_point(orbit))
            && start.improves(&candidate)
        {
            start.initial.copy_from_slice(step.as_slice());
            start.value = candidate;
        }
    }
    Ok(start)
}
