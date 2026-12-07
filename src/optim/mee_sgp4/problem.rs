use super::{MeeElement, MeeFitOptions, elements::Elements};
use crate::{
    kernels::{
        Evaluation, KernelError, PreparedBatch, Result, StationGeometry, V6, propagate_sgp4_gcrf,
        wrap_pi,
    },
    measurements::{JointBatch, Observable},
    optim::ContactId,
};
use numeris::{DynMatrix, DynVector};
use satkit::Instant;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Copy, Clone)]
pub(super) enum Bias {
    Fixed(f64),
    Free(usize),
}

impl Bias {
    pub fn value(self, parameters: &[f64]) -> f64 {
        match self {
            Self::Fixed(hz) => hz,
            Self::Free(index) => parameters[index],
        }
    }
}

struct Reading<'a> {
    data: &'a JointBatch,
    station: &'a StationGeometry,
    local: usize,
    epoch: usize,
    offset: usize,
    azimuth: Option<usize>,
    bias: Option<Bias>,
}

pub(super) struct Problem<'a> {
    pub elements: Elements,
    pub active: &'a [MeeElement],
    pub biases: BTreeMap<ContactId, Bias>,
    readings: Vec<Reading<'a>>,
    epochs: Vec<Instant>,
    span_days: f64,
    rows: usize,
    columns: usize,
}

fn channels(data: &JointBatch) -> Result<(bool, Option<usize>)> {
    use Observable::{AzimuthElevation, Doppler};
    match data.observables() {
        [Doppler { .. }] => Ok((true, None)),
        [Doppler { .. }, AzimuthElevation] => Ok((true, Some(1))),
        [AzimuthElevation] => Ok((false, Some(0))),
        _ => Err(KernelError::InvalidInput(
            "MEE fit accepts Doppler and azimuth/elevation",
        )),
    }
}

fn prepare_biases(
    contacts: BTreeSet<ContactId>,
    options: &MeeFitOptions,
) -> Result<(BTreeMap<ContactId, Bias>, usize)> {
    if contacts.is_empty() {
        return Err(KernelError::InvalidInput(
            "MEE fit requires Doppler observations",
        ));
    }
    if options
        .fixed_bias_hz
        .iter()
        .any(|(id, hz)| !contacts.contains(id) || !hz.is_finite())
    {
        return Err(KernelError::InvalidInput(
            "fixed bias requires a Doppler contact and finite Hz",
        ));
    }
    let mut columns = options.active_elements.len();
    let biases: BTreeMap<_, _> = contacts
        .into_iter()
        .map(|id| {
            let bias = match options.fixed_bias_hz.get(&id) {
                Some(hz) => Bias::Fixed(*hz),
                None => {
                    columns += 1;
                    Bias::Free(columns - 1)
                }
            };
            (id, bias)
        })
        .collect();
    Ok((biases, columns))
}

impl<'a> Problem<'a> {
    pub fn new(
        elements: Elements,
        batches: &[(ContactId, &'a PreparedBatch<'_>)],
        options: &'a MeeFitOptions,
    ) -> Result<Self> {
        let mut groups = Vec::new();
        let mut epochs = BTreeSet::new();
        let mut contacts = BTreeSet::new();
        for &(id, batch) in batches {
            let data = batch.calibrated_data()?;
            let (doppler, azimuth) = channels(data)?;
            if doppler {
                contacts.insert(id);
            }
            epochs.extend(batch.timestamps().iter().copied());
            groups.push((id, batch.geometry(), data, doppler, azimuth));
        }
        let (biases, columns) = prepare_biases(contacts, options)?;
        let active = &options.active_elements;
        let epochs: Vec<_> = epochs.into_iter().collect();
        let indices: BTreeMap<_, _> = epochs.iter().copied().zip(0..).collect();
        let mut readings = Vec::new();
        let mut rows = 0;
        for (id, geometry, data, doppler, azimuth) in groups {
            let bias = doppler.then(|| biases[&id]);
            for (local, station) in geometry.iter_rows().enumerate() {
                readings.push(Reading {
                    data,
                    station,
                    local,
                    epoch: indices[&geometry.timestamps()[local]],
                    offset: rows,
                    azimuth,
                    bias,
                });
                rows += data.dimension();
            }
        }
        let span_days = epochs
            .iter()
            .map(|&t| (t - elements.message.epoch).as_days().abs())
            .fold(0.0, f64::max);
        Ok(Self {
            elements,
            active,
            biases,
            readings,
            epochs,
            span_days,
            rows,
            columns,
        })
    }

    pub fn initial(&self) -> DynVector<f64> {
        let mut x = DynVector::zeros(self.columns);
        for (i, element) in self.active.iter().enumerate() {
            x[i] = self.elements.initial[*element as usize];
        }
        x
    }

    pub fn orbit(&self, x: &DynVector<f64>) -> [f64; 7] {
        let mut orbit = self.elements.initial;
        for (i, element) in self.active.iter().enumerate() {
            orbit[*element as usize] = x[i];
        }
        orbit
    }

    fn trajectory(&mut self, orbit: [f64; 7]) -> Result<Vec<V6>> {
        self.elements.apply(orbit)?;
        propagate_sgp4_gcrf(&mut self.elements.message, &self.epochs)
    }

    fn derivative(&mut self, orbit: [f64; 7], element: MeeElement) -> Result<Vec<V6>> {
        let k = element as usize;
        let mut step = element.step(orbit[k], self.span_days);
        for attempt in 0..20 {
            let mut plus = orbit;
            let mut minus = orbit;
            plus[k] += step;
            minus[k] -= step;
            if minus[k] == orbit[k] || plus[k] == orbit[k] {
                return Err(KernelError::Numerical(
                    "MEE finite difference below floating-point resolution",
                ));
            }
            let pair = self
                .trajectory(plus)
                .and_then(|p| Ok((p, self.trajectory(minus)?)));
            match pair {
                Ok((p, m)) => {
                    return Ok(p
                        .into_iter()
                        .zip(m)
                        .map(|(p, m)| (p - m) / (plus[k] - minus[k]))
                        .collect());
                }
                Err(KernelError::InvalidInput(_) | KernelError::Tle(_)) if attempt < 19 => {
                    step *= 0.5
                }
                Err(e) => return Err(e),
            }
        }
        Err(KernelError::Numerical("MEE finite difference failed"))
    }

    pub fn evaluate(&mut self, x: &DynVector<f64>, linearize: bool) -> Result<Evaluation> {
        let orbit = self.orbit(x);
        let states = self.trajectory(orbit)?;
        let mut derivatives = Vec::new();
        let columns = if linearize { self.columns } else { 0 };
        if linearize {
            for &element in self.active {
                derivatives.push(self.derivative(orbit, element)?);
            }
        }
        let mut output = Evaluation::default();
        output.resize(self.rows, columns)?;
        for row in &self.readings {
            row.evaluate(
                self.epochs[row.epoch],
                &states[row.epoch],
                &derivatives,
                x.as_slice(),
                &mut output,
            )?;
        }
        output.check_finite()?;
        Ok(output)
    }
}

impl Reading<'_> {
    fn evaluate(
        &self,
        time: Instant,
        state: &V6,
        derivatives: &[Vec<V6>],
        parameters: &[f64],
        output: &mut Evaluation,
    ) -> Result<()> {
        let (predicted, partial) = self
            .data
            .prediction(state, self.station, time, self.local)?;
        let (observed, lower) = self.data.observed_and_lower(self.local);
        let mut residual = [0.0; 3];
        for (j, &value) in observed.iter().enumerate() {
            residual[j] = predicted[j] - value;
        }
        if let Some(bias) = self.bias {
            residual[0] += bias.value(parameters);
        }
        if let Some(az) = self.azimuth {
            residual[az] = wrap_pi(residual[az]);
        }
        output.residual.as_mut_slice()[self.offset..self.offset + observed.len()]
            .copy_from_slice(whiten(&mut residual, lower));
        for (k, slope) in derivatives.iter().enumerate() {
            let column = partial * slope[self.epoch];
            let mut block = [column[0], column[1], column[2]];
            write_column(
                &mut output.jacobian,
                self.offset,
                k,
                whiten(&mut block, lower),
            );
        }
        if !derivatives.is_empty()
            && let Some(Bias::Free(k)) = self.bias
        {
            write_column(
                &mut output.jacobian,
                self.offset,
                k,
                whiten(&mut [1.0, 0.0, 0.0], lower),
            );
        }
        Ok(())
    }
}

fn whiten<'a>(block: &'a mut [f64; 3], lower: &DynMatrix<f64>) -> &'a [f64] {
    for i in 0..lower.nrows() {
        let prior: f64 = (0..i).map(|j| lower[(i, j)] * block[j]).sum();
        block[i] = (block[i] - prior) / lower[(i, i)];
    }
    &block[..lower.nrows()]
}

fn write_column(jacobian: &mut DynMatrix<f64>, offset: usize, k: usize, values: &[f64]) {
    for (i, &value) in values.iter().enumerate() {
        jacobian[(offset + i, k)] = value;
    }
}
