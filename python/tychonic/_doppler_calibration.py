"""Gaussian Doppler calibration with a fixed orbit and per-contact biases."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from . import _native
from .verification import EstimateArc

if TYPE_CHECKING:
    from .api import TLE, ForceModel, StateEstimate, TrackingData


@dataclass(frozen=True, eq=False)
class DopplerCalibration:
    """Fitted Doppler parameters and residuals, conditional on the reference orbit.

    Residuals are observed minus predicted, in Doppler-bearing batch and row
    order. The local covariance has axes (Hz, s) and is absent at a lag bound.
    """

    center_frequency_hz: float
    timestamp_correction_s: float
    sigma_hz: float
    bias_by_contact_hz: Mapping[UUID, float]
    residuals_hz: tuple[NDArray[np.float64], ...]
    log_likelihood: float
    at_lag_bound: bool
    frequency_lag_covariance: NDArray[np.float64] | None


@dataclass(frozen=True)
class _DopplerRows:
    epochs: tuple[str, ...]
    station: tuple[float, float, float]
    nominal_hz: float
    observed_hz: NDArray[np.float64]
    contacts: tuple[UUID, ...]
    groups: NDArray[np.intp]
    counts: NDArray[np.intp]
    first_rows: NDArray[np.intp]
    batch_sizes: tuple[int, ...]

    @classmethod
    def from_tracking(cls, tracking):
        batches = [batch for batch in tracking.batches if batch.doppler_hz is not None]
        if not batches:
            raise ValueError("calibration requires Doppler observations")
        samples = batches[0].samples
        station, nominal = samples.station, samples.carrier_hz
        columns = []
        epochs = []
        contact_index = {}
        groups = []
        for batch in batches:
            samples = batch.samples
            if samples.station != station or samples.carrier_hz != nominal:
                raise ValueError("calibration requires one station and nominal carrier")
            values = np.asarray(batch.doppler_hz, dtype=np.float64)
            if values.shape != (len(samples.epochs),) or not np.isfinite(values).all():
                raise ValueError(
                    "calibration requires one finite Doppler value per epoch"
                )
            columns.append(values)
            epochs.extend(samples.epochs)
            group = contact_index.setdefault(samples.contact_id, len(contact_index))
            groups.extend([group] * values.size)
        indices = np.asarray(groups, dtype=np.intp)
        return cls(
            tuple(epochs),
            (station.latitude_deg, station.longitude_deg, station.altitude_m),
            nominal,
            np.concatenate(columns),
            tuple(contact_index),
            indices,
            np.bincount(indices),
            np.unique(indices, return_index=True)[1],
            tuple(values.size for values in columns),
        )

    def mean_by_contact(self, values):
        return np.bincount(self.groups, weights=values) / self.counts

    def center_by_contact(self, values):
        # Equal readings should yield exactly zero leverage even after summation.
        relative = values - values[self.first_rows][self.groups]
        return relative - self.mean_by_contact(relative)[self.groups]


def _lag_interval(bounds):
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("lag_bounds_s must contain two increasing finite values")
    return float(bounds[0]), float(bounds[1])


def _reference_sampler(reference, force_model, epochs, bounds):
    from .api import ForceModel, StateEstimate

    if isinstance(reference, StateEstimate):
        if not isinstance(force_model, ForceModel):
            raise ValueError("a StateEstimate reference requires a ForceModel")
        config, state, _ = reference._export_args((), force_model)
        return lambda shifted: _native.arc(config, state, shifted)
    if force_model is not None:
        raise ValueError("force_model is only used with a StateEstimate reference")
    if isinstance(reference, EstimateArc):
        canonical = _native.shift_epochs(epochs, 0.0)
        first = _native.shift_epochs([min(canonical)], bounds[0])[0]
        last = _native.shift_epochs([max(canonical)], bounds[1])[0]
        if first < reference.epochs[0] or last > reference.epochs[-1]:
            raise ValueError(
                "reference arc must cover all Doppler epochs over lag_bounds_s"
            )
        return lambda shifted: [reference._state_at(epoch)[0] for epoch in shifted]
    if isinstance(reference, tuple) and len(reference) == 2:
        tle = "\n".join(reference)
        return lambda shifted: _native.tle_arc(tle, shifted)
    raise TypeError("reference must be an EstimateArc, StateEstimate, or two-line TLE")


def _profile(rows, factors):
    # Work about the nominal carrier to keep the regression in Doppler units.
    shifted_hz = rows.observed_hz - rows.nominal_hz * factors
    centered_factors = rows.center_by_contact(factors)
    leverage = centered_factors @ centered_factors
    if leverage <= np.finfo(float).tiny:
        return None
    centered_hz = rows.center_by_contact(shifted_hz)
    carrier_delta = (centered_factors @ centered_hz) / leverage
    residuals = centered_hz - carrier_delta * centered_factors
    return float(rows.nominal_hz + carrier_delta), residuals


def _minimize_lag(objective, bounds):
    try:
        from scipy.optimize import minimize_scalar
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        raise ImportError(
            "install tychonic[calibration] to fit Doppler calibration"
        ) from error

    grid = np.linspace(*bounds, 65)
    scores = np.array([objective(lag) for lag in grid])
    candidates = [(score, lag) for score, lag in zip(scores, grid, strict=True)]
    neighbors = np.pad(scores, 1, constant_values=np.inf)
    left, right = neighbors[:-2], neighbors[2:]
    minima = np.flatnonzero(
        (scores <= np.minimum(left, right)) & (scores < np.maximum(left, right))
    )
    for index in minima:
        result = minimize_scalar(
            objective,
            bounds=(grid[max(0, index - 1)], grid[min(grid.size - 1, index + 1)]),
            method="bounded",
            options={"xatol": 1e-6},
        )
        if result.success:
            candidates.append((result.fun, result.x))
    score, lag = min(candidates, key=lambda pair: pair[0])
    # Check the neighboring epochs at the microsecond resolution of Satkit.
    nearest_us = round(lag * 1e6)
    for offset in range(-2, 3):
        candidate = (nearest_us + offset) / 1e6
        if bounds[0] <= candidate <= bounds[1] and objective(candidate) < score:
            score, lag = objective(candidate), candidate
    return float(lag), float(score)


def _frequency_lag_covariance(rows, factors_at, factors, center, lag, bounds, variance):
    from .api import RankDeficientError

    # Use a stencil above Satkit's microsecond resolution and inside coverage.
    lower = max(bounds[0], lag - 0.01)
    upper = min(bounds[1], lag + 0.01)
    lag_slope = center * (factors_at(upper) - factors_at(lower)) / (upper - lower)
    jacobian = np.column_stack(
        (rows.center_by_contact(factors), rows.center_by_contact(lag_slope))
    )
    # Assess rank in MHz and seconds so that the units are comparable.
    scales = np.array([1e6, 1.0])
    _, singular, vt = np.linalg.svd(jacobian * scales, full_matrices=False)
    rank = int(np.count_nonzero(singular > np.sqrt(np.finfo(float).eps) * singular[0]))
    if rank < 2:
        contacts = len(rows.contacts)
        raise RankDeficientError(contacts + rank, contacts + 2)
    inverse = scales[:, None] * vt.T / singular
    covariance = variance * (inverse @ inverse.T)
    covariance.setflags(write=False)
    return covariance


def fit_doppler_calibration(
    tracking: TrackingData,
    reference: EstimateArc | TLE | StateEstimate,
    *,
    lag_bounds_s: tuple[float, float],
    force_model: ForceModel | None = None,
) -> DopplerCalibration:
    """Fit a common frequency, timestamp correction and sigma across contacts.

    The timestamp correction adds to the recorded epoch. Each contact has a
    separate constant receiver bias. Doppler is the shift relative to the
    common nominal carrier, and receding range rate yields negative Doppler.
    """
    from .api import FitError, RankDeficientError

    rows = _DopplerRows.from_tracking(tracking)
    count, contacts = rows.observed_hz.size, len(rows.contacts)
    if count <= contacts + 2:
        raise ValueError(
            "calibration requires more Doppler readings than mean parameters"
        )
    bounds = _lag_interval(lag_bounds_s)
    sample = _reference_sampler(reference, force_model, rows.epochs, bounds)

    def factors_at(lag):
        shifted = _native.shift_epochs(rows.epochs, lag)
        states = sample(shifted)
        return np.asarray(_native.doppler_factors(shifted, rows.station, states))

    has_carrier_leverage = False

    @cache
    def objective(lag):
        nonlocal has_carrier_leverage
        profile = _profile(rows, factors_at(lag))
        if profile is None:
            return np.inf
        has_carrier_leverage = True
        center, residuals = profile
        if center <= 0 or not np.isfinite(center):
            return np.inf
        return float(residuals @ residuals)

    lag, rss = _minimize_lag(objective, bounds)
    if not has_carrier_leverage:
        raise RankDeficientError(contacts, contacts + 2)
    if not np.isfinite(rss):
        raise FitError("Doppler calibration found no finite positive center frequency")
    factors = factors_at(lag)
    center, residuals = _profile(rows, factors)
    return _result(
        rows, factors_at, factors, center, lag, bounds, residuals, rss / count
    )


def _result(rows, factors_at, factors, center, lag, bounds, residuals, variance):
    from .api import FitError

    covariance = _frequency_lag_covariance(
        rows, factors_at, factors, center, lag, bounds, variance
    )
    # Exact synthetic data can leave roundoff in the centered residuals.
    scale = max(1.0, np.max(np.abs(rows.observed_hz)), np.max(np.abs(center * factors)))
    sigma = np.sqrt(variance)
    if sigma <= 16 * np.finfo(float).eps * scale:
        raise FitError("Doppler calibration has zero residual variance")
    bias = rows.mean_by_contact(rows.observed_hz - center * factors)
    bias -= center - rows.nominal_hz
    bias_by_contact = dict(zip(rows.contacts, map(float, bias), strict=True))
    residuals.setflags(write=False)
    at_bound = min(lag - bounds[0], bounds[1] - lag) <= 1e-6
    log_likelihood = -0.5 * residuals.size * (np.log(2 * np.pi * variance) + 1)
    return DopplerCalibration(
        center_frequency_hz=center,
        timestamp_correction_s=lag,
        sigma_hz=float(sigma),
        bias_by_contact_hz=MappingProxyType(bias_by_contact),
        residuals_hz=tuple(np.split(residuals, np.cumsum(rows.batch_sizes)[:-1])),
        log_likelihood=float(log_likelihood),
        at_lag_bound=at_bound,
        frequency_lag_covariance=None if at_bound else covariance,
    )
