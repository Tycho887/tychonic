use super::{ConstrainedRangeRateProblem, ProjectedOrbit, RateRow};
use crate::kernels::{Evaluation, KernelError, Result};

/// Loss applied to each range-rate residual after whitening by its measurement sigma.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// Half the squared residual.
    #[default]
    L2,
    /// Quadratic through `f_scale`, then linear in the absolute residual.
    Huber,
    /// Logarithmic cost with decreasing influence beyond `f_scale`.
    Cauchy,
}

impl Loss {
    /// Cost and derivative with respect to the signed whitened residual.
    pub(in crate::optim) fn cost_slope(self, r: f64, scale: f64) -> (f64, f64) {
        match self {
            Self::Huber if r.abs() > scale => (scale * (r.abs() - 0.5 * scale), scale.copysign(r)),
            Self::Cauchy => {
                let z = (r / scale).powi(2);
                if z < f64::EPSILON {
                    return (0.5 * r * r, r);
                }
                if z.is_infinite() {
                    // log(1 + (r/s)^2) / 2 rounds to log(|r|) - log(s) here.
                    let log_ratio = r.abs().ln() - scale.ln();
                    return (scale * (scale * log_ratio), scale * (scale / r));
                }
                (0.5 * (scale * z.ln_1p()) * scale, r / (1.0 + z))
            }
            _ => (0.5 * r * r, r),
        }
    }
}

pub(super) struct RateObjective {
    pub rss: f64,
    pub cost: f64,
    pub orbit_gradient: [f64; 7],
    pub bias_gradient: Vec<f64>,
}

impl RateObjective {
    pub(super) fn l2(rates: &Evaluation) -> Result<Self> {
        let rss = rates.rss();
        let orbit_gradient = std::array::from_fn(|k| {
            (0..rates.residual.len())
                .map(|i| rates.jacobian[(i, k)] * rates.residual[i])
                .sum()
        });
        Self {
            rss,
            cost: 0.5 * rss,
            orbit_gradient,
            bias_gradient: Vec::new(),
        }
        .checked()
    }

    fn checked(self) -> Result<Self> {
        if self.rss.is_finite()
            && self.cost.is_finite()
            && self
                .orbit_gradient
                .iter()
                .chain(&self.bias_gradient)
                .all(|g| g.is_finite())
        {
            Ok(self)
        } else {
            Err(KernelError::Numerical(
                "nonfinite range-rate loss or gradient",
            ))
        }
    }
}

// Adding an unrestricted correction to the projected mean recovers every
// physical bias. In these coordinates the projected orbit Jacobian already
// includes the derivative of that mean. Normalize each extra Jacobian column
// to unit length to keep its scale comparable to the orbit coordinates.
struct BiasColumn {
    contact: usize,
    rows: Vec<usize>,
    scale: f64,
}

pub(super) struct RateLoss<'a> {
    loss: Loss,
    f_scale: f64,
    rows: &'a [RateRow],
    columns: Vec<BiasColumn>,
}

impl<'a> RateLoss<'a> {
    pub fn new(model: &'a ConstrainedRangeRateProblem, loss: Loss, f_scale: f64) -> Self {
        let mut columns = Vec::new();
        if loss != Loss::L2 {
            for (contact, rows) in model.bias_map.rows_by_contact().into_iter().enumerate() {
                // A single observation is fitted exactly by its contact bias.
                if rows.len() > 1 {
                    let norm_sq: f64 = rows.iter().map(|&i| model.rates[i].weight.powi(2)).sum();
                    columns.push(BiasColumn {
                        contact,
                        rows,
                        scale: norm_sq.sqrt().recip(),
                    });
                }
            }
        }
        Self {
            loss,
            f_scale,
            rows: &model.rates,
            columns,
        }
    }

    fn median_offsets(&self, rates: &Evaluation) -> Vec<f64> {
        self.columns
            .iter()
            .map(|col| {
                let mut offsets: Vec<_> = col
                    .rows
                    .iter()
                    .map(|&i| -rates.residual[i] / self.rows[i].weight)
                    .collect();
                offsets.sort_unstable_by(f64::total_cmp);
                let mid = offsets.len() / 2;
                offsets[(offsets.len() - 1) / 2].midpoint(offsets[mid]) / col.scale
            })
            .collect()
    }

    pub fn evaluate(&self, rates: &Evaluation, offsets: &[f64]) -> Result<RateObjective> {
        if self.loss == Loss::L2 {
            return RateObjective::l2(rates);
        }
        let mut value = RateObjective {
            rss: 0.,
            cost: 0.,
            orbit_gradient: [0.; 7],
            bias_gradient: Vec::with_capacity(offsets.len()),
        };
        for (col, &offset) in self.columns.iter().zip(offsets) {
            let mut bias_gradient = 0.;
            for &i in &col.rows {
                let partial = col.scale * self.rows[i].weight;
                let r = rates.residual[i] + partial * offset;
                let (cost, slope) = self.loss.cost_slope(r, self.f_scale);
                value.cost += cost;
                value.rss += r * r;
                bias_gradient += slope * partial;
                for (k, g) in value.orbit_gradient.iter_mut().enumerate() {
                    *g += slope * rates.jacobian[(i, k)];
                }
            }
            value.bias_gradient.push(bias_gradient);
        }
        value.checked()
    }

    pub fn physical_biases(&self, mut means: Vec<f64>, offsets: &[f64]) -> Result<Vec<f64>> {
        for (column, offset) in self.columns.iter().zip(offsets) {
            means[column.contact] += column.scale * offset;
        }
        if !means.iter().all(|b| b.is_finite()) {
            return Err(KernelError::Numerical("nonfinite contact bias"));
        }
        Ok(means)
    }

    pub fn initial_point(&self, orbit: ProjectedOrbit) -> Result<FitPoint> {
        let offsets = self.median_offsets(&orbit.rates);
        self.point(orbit, offsets)
    }

    pub fn point(&self, orbit: ProjectedOrbit, offsets: Vec<f64>) -> Result<FitPoint> {
        let objective = self.evaluate(&orbit.rates, &offsets)?;
        Ok(FitPoint {
            orbit,
            offsets,
            objective,
        })
    }
}

pub(super) struct FitPoint {
    pub orbit: ProjectedOrbit,
    pub offsets: Vec<f64>,
    pub objective: RateObjective,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn costs_and_influence_use_whitened_units() {
        let scale = 2.;
        for loss in [Loss::L2, Loss::Huber, Loss::Cauchy] {
            assert_eq!(loss.cost_slope(0., scale), (0., 0.));
            for r in [-20., -2., -0.5, 0.5, 2., 20.] {
                let (cost, slope) = loss.cost_slope(r, scale);
                let h = 1e-6;
                let fd =
                    (loss.cost_slope(r + h, scale).0 - loss.cost_slope(r - h, scale).0) / (2. * h);
                assert!((slope - fd).abs() < 3e-7);
                assert_eq!(loss.cost_slope(-r, scale), (cost, -slope));
            }
        }
        assert_eq!(Loss::Huber.cost_slope(2., scale), (2., 2.));
        assert_eq!(Loss::Huber.cost_slope(20., scale), (38., 2.));
        assert_eq!(
            Loss::Cauchy.cost_slope(20., scale),
            (2. * 101.0_f64.ln(), 20. / 101.)
        );
        assert_eq!(Loss::Cauchy.cost_slope(1., 1e250), (0.5, 1.));
        let (cost, slope) = Loss::Cauchy.cost_slope(1e150, 1e-10);
        assert!((cost / (1e-20 * 1e160_f64.ln()) - 1.).abs() < 1e-14);
        assert!((slope / 1e-170 - 1.).abs() < 1e-14);
    }
}
