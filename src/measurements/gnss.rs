//! Calibrated Cartesian receiver fixes shared by batch OD and the orbit EKF.
use crate::{
    estimate::{MeasurementModel, Observation},
    kernels::{Evaluation, KernelError, Result, Sensitivities, V3, V6},
};
use numeris::{DynMatrix, DynVector, Matrix, Vector, dynmatrix::DynCholesky};
use satkit::{Instant, frametransform};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixFrame {
    Gcrf,
    Itrf,
}

#[derive(Debug)]
pub struct CartesianSensor<const M: usize>;

impl<const M: usize> MeasurementModel<M> for CartesianSensor<M> {
    fn evaluate(&self, state: &V6) -> Result<(Vector<f64, M>, Matrix<f64, M, 6>)> {
        if !matches!(M, 3 | 6) {
            return Err(KernelError::InvalidInput("GNSS measurement dimension"));
        }
        Ok((
            Vector::from_slice(&state.as_slice()[..M]),
            Matrix::from_fn(|i, j| f64::from(i == j)),
        ))
    }
}

#[derive(Debug)]
struct Fix {
    value: DynVector<f64>,
    covariance: DynMatrix<f64>,
    factor: DynCholesky<f64>,
}

/// Immutable, homogeneous position or position/velocity fixes in receiver order.
#[derive(Debug)]
pub struct GnssBatch {
    times: Vec<Instant>,
    fixes: Vec<Fix>,
    dimension: usize,
}

impl GnssBatch {
    pub fn new(
        times: Vec<Instant>,
        values: Vec<DynVector<f64>>,
        covariances: Vec<DynMatrix<f64>>,
        frame: FixFrame,
    ) -> Result<Self> {
        let dimension = values.first().map_or(0, |value| value.len());
        if !matches!(dimension, 3 | 6)
            || times.len() != values.len()
            || times.len() != covariances.len()
            || times.contains(&Instant::INVALID)
        {
            return Err(KernelError::InvalidInput(
                "GNSS times, values or covariance dimensions",
            ));
        }
        let fixes = values
            .into_iter()
            .zip(covariances)
            .zip(&times)
            .map(|((v, p), t)| prepare(v, p, *t, dimension, frame))
            .collect::<Result<_>>()?;
        Ok(Self {
            times,
            fixes,
            dimension,
        })
    }

    pub fn timestamps(&self) -> &[Instant] {
        &self.times
    }
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    pub fn values(&self) -> impl Iterator<Item = &DynVector<f64>> {
        self.fixes.iter().map(|f| &f.value)
    }

    pub fn observation<const M: usize>(
        &self,
        row: usize,
    ) -> Result<Observation<M, CartesianSensor<M>>> {
        let f = self
            .fixes
            .get(row)
            .filter(|_| M == self.dimension)
            .ok_or(KernelError::InvalidInput("GNSS row or dimension"))?;
        Ok(Observation {
            time: self.times[row],
            model: CartesianSensor,
            value: Vector::from_slice(f.value.as_slice()),
            covariance: Matrix::from_fn(|i, j| f.covariance[(i, j)]),
        })
    }

    pub(crate) fn evaluate(
        &self,
        sens: &Sensitivities,
        mapping: &[usize],
        output: &mut Evaluation,
        rows: usize,
    ) -> Result<()> {
        let cols = sens.columns()?;
        output.resize(rows, cols)?;
        sens.validate_mapping(&self.times, Some(mapping))?;
        for (i, (fix, &index)) in self.fixes.iter().zip(mapping).enumerate() {
            let start = i * self.dimension;
            let lower = fix.factor.l();
            for j in 0..self.dimension {
                let row = start + j;
                let correction: f64 = (0..j)
                    .map(|k| lower[(j, k)] * output.residual[start + k])
                    .sum();
                output.residual[row] =
                    (sens.states()[index][j] - fix.value[j] - correction) / lower[(j, j)];
                for col in 0..cols {
                    let derivative = if col == 6 {
                        sens.state_dcd()[index][j]
                    } else {
                        sens.stm()[index][(j, col)]
                    };
                    let correction: f64 = (0..j)
                        .map(|k| lower[(j, k)] * output.jacobian[(start + k, col)])
                        .sum();
                    output.jacobian[(row, col)] = (derivative - correction) / lower[(j, j)];
                }
            }
        }
        Ok(())
    }
}

fn prepare(
    v: DynVector<f64>,
    p: DynMatrix<f64>,
    t: Instant,
    m: usize,
    frame: FixFrame,
) -> Result<Fix> {
    if v.len() != m || !v.as_slice().iter().all(|x| x.is_finite()) {
        return Err(KernelError::InvalidInput("GNSS fix dimensions or values"));
    }
    let factor = super::factor_covariance(&p, m)?;
    if frame == FixFrame::Gcrf {
        return Ok(Fix {
            value: v,
            covariance: p,
            factor,
        });
    }
    let transform = itrf_transform(t, m)?;
    let value = DynVector::from_fn(m, |i| (0..m).map(|j| transform[(i, j)] * v[j]).sum::<f64>());
    let rotated = &transform * &p * transform.transpose();
    let covariance = DynMatrix::from_fn(m, m, |i, j| 0.5 * rotated[(i, j)] + 0.5 * rotated[(j, i)]);
    let factor = super::factor_covariance(&covariance, m)?;
    if !value.as_slice().iter().all(|x| x.is_finite()) {
        return Err(KernelError::Numerical(
            "ITRF transformation exceeds numeric range",
        ));
    }
    Ok(Fix {
        value,
        covariance,
        factor,
    })
}

// The state transform is linear at fixed time. Its position basis images give
// both R and the velocity sweep; the velocity-to-velocity block is also R.
fn itrf_transform(t: Instant, m: usize) -> Result<DynMatrix<f64>> {
    if satkit::earth_orientation_params::get(&t).is_none() {
        return Err(KernelError::InvalidInput(
            "ITRF transformation requires Earth orientation data",
        ));
    }
    let mut transform = DynMatrix::zeros(m, m);
    for j in 0..3 {
        let mut unit = V3::zeros();
        unit[j] = 1.0;
        let (r, v) = frametransform::itrf_to_gcrf_state(&unit, &V3::zeros(), &t);
        for i in 0..3 {
            transform[(i, j)] = r[i];
            if m == 6 {
                transform[(3 + i, j)] = v[i];
                transform[(3 + i, 3 + j)] = r[i];
            }
        }
    }
    Ok(transform)
}
