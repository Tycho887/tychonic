"""Calibration against independently projected synthetic Doppler measurements."""

from dataclasses import replace
from uuid import UUID

import numpy as np
import pytest
import satkit as sk
import tychonic as tc

pytest.importorskip("scipy")

TLE = (
    "1 25544U 98067A   24356.58519896  .00014389  00000-0  25222-3 0  9992",
    "2 25544  51.6403 106.8969 0007877   6.1421 113.2479 15.50801739487617",
)
ORIGIN = sk.time.from_rfc3339("2024-12-21T13:50:01Z")
STATION = tc.GroundStation("receiver", 48.5, -111, 400)
NOMINAL = 2.23e9
CENTER = NOMINAL + 250_000
SIGMA = 0.65
BIAS = {UUID(int=1): 19.0, UUID(int=2): -3.5}


def _epochs(seconds):
    return [(ORIGIN + sk.duration.from_seconds(t)).to_rfc3339() for t in seconds]


def _tle_states(epochs):
    times = [sk.time.from_rfc3339(epoch) for epoch in epochs]
    source = sk.TLE.from_lines(TLE)[0]
    positions, velocities = sk.sgp4(source, times)
    return np.array(
        [
            np.concatenate(
                sk.frametransform.transform_state(sk.frame.TEME, sk.frame.GCRF, t, r, v)
            )
            for t, r, v in zip(times, positions, velocities, strict=True)
        ]
    )


def _doppler_factor(epochs, states):
    site = sk.itrfcoord(
        latitude_deg=STATION.latitude_deg,
        longitude_deg=STATION.longitude_deg,
        altitude=STATION.altitude_m,
    ).vector
    site_velocity = np.cross([0, 0, sk.consts.omega_earth], site)
    factors = []
    for epoch, state in zip(epochs, states, strict=True):
        rotation = sk.frametransform.qitrf2gcrf_approx(sk.time.from_rfc3339(epoch))
        line = state[:3] - rotation * site
        rate = line @ (state[3:] - rotation * site_velocity) / np.linalg.norm(line)
        factors.append(-rate / 299_792_458)
    return np.array(factors)


def _tracking(sample, *, lag=2.375, sigma=SIGMA):
    rng = np.random.default_rng(402)
    tracking = tc.TrackingData(UUID(int=42))
    for (contact, bias), start in zip(BIAS.items(), (0, 5820), strict=True):
        seconds = start + rng.permutation(np.arange(48) * 9.0)
        shifted = _epochs(seconds + lag)
        true_shift = CENTER * _doppler_factor(shifted, sample(shifted))
        readings = (CENTER - NOMINAL) + bias + true_shift + rng.normal(0, sigma, 48)
        for part in (slice(None, 24), slice(24, None)):
            samples = tc.ContactSamples(
                contact, STATION, _epochs(seconds[part]), NOMINAL
            )
            if part.start is None:
                tracking.add_doppler(samples, readings[part], sigma_hz=700)
                continue
            tracking.add_joint(
                tc.ObservationBatch(
                    samples=samples,
                    doppler_hz=readings[part],
                    azimuth_rad=np.zeros(24),
                    elevation_rad=np.zeros(24),
                    covariance=np.eye(3),
                )
            )
    tracking.add_joint(
        tc.ObservationBatch(
            samples=tc.ContactSamples(next(iter(BIAS)), STATION, _epochs([0, 1])),
            azimuth_rad=np.zeros(2),
            elevation_rad=np.zeros(2),
            covariance=np.eye(2),
        )
    )
    return tracking


def _assert_recovery(fit, expected_lag):
    assert fit.center_frequency_hz == pytest.approx(CENTER, abs=20_000)
    assert fit.timestamp_correction_s == pytest.approx(expected_lag, abs=0.02)
    assert fit.sigma_hz == pytest.approx(SIGMA, abs=0.12)
    assert not fit.at_lag_bound
    covariance = fit.frequency_lag_covariance
    assert np.all(np.linalg.eigvalsh(covariance) > 0)
    errors = [
        fit.center_frequency_hz - CENTER,
        fit.timestamp_correction_s - expected_lag,
    ]
    assert np.all(np.abs(errors) <= 4 * np.sqrt(np.diag(covariance)))
    assert fit.bias_by_contact_hz.keys() == BIAS.keys()
    for contact, expected_bias in BIAS.items():
        # Bias and carrier share the same constant term in the recorded shift.
        compensated = fit.bias_by_contact_hz[contact] + fit.center_frequency_hz - CENTER
        assert compensated == pytest.approx(expected_bias, abs=1.0)


def test_tle_doppler_calibration_recovers_parameters_and_likelihood():
    tracking = _tracking(_tle_states)
    fit = tc.fit_doppler_calibration(tracking, TLE, lag_bounds_s=(-5, 5))
    _assert_recovery(fit, 2.375)
    expected_residuals = []
    for batch in tracking.batches[:4]:
        samples = batch.samples
        shift = sk.duration.from_seconds(fit.timestamp_correction_s)
        epochs = [
            (sk.time.from_rfc3339(t) + shift).to_rfc3339() for t in samples.epochs
        ]
        expected = fit.center_frequency_hz * _doppler_factor(
            epochs, _tle_states(epochs)
        )
        expected += fit.center_frequency_hz - NOMINAL
        expected += fit.bias_by_contact_hz[samples.contact_id]
        expected_residuals.append(batch.doppler_hz - expected)
    np.testing.assert_allclose(fit.residuals_hz, expected_residuals, atol=5e-9)
    residuals = np.concatenate(expected_residuals)
    assert fit.sigma_hz == pytest.approx(np.sqrt(np.mean(residuals**2)))
    logpdf = -0.5 * (residuals / fit.sigma_hz) ** 2
    logpdf -= np.log(fit.sigma_hz * np.sqrt(2 * np.pi))
    assert fit.log_likelihood == pytest.approx(logpdf.sum())


def test_interpolated_arc_and_negative_correction():
    knots = _epochs(np.r_[np.arange(-12, 441, 4), np.arange(5808, 6261, 4)])
    arc = tc.EstimateArc(knots, _tle_states(knots))
    tracking = _tracking(_tle_states, lag=-2.375)
    result = tc.fit_doppler_calibration(tracking, arc, lag_bounds_s=(-5, 5))
    _assert_recovery(result, -2.375)
    with pytest.raises(ValueError, match="cover all Doppler epochs"):
        tc.fit_doppler_calibration(tracking, arc, lag_bounds_s=(-20, 5))


def test_state_reference_with_force_model():
    epoch = _epochs([0])[0]
    xyz, velocity = _tle_states([epoch])[0].reshape(2, 3)
    state = tc.StateEstimate(epoch, xyz, velocity, doppler_bias_hz=50_000)
    forces = tc.ForceModel(
        sun_gravity=False, moon_gravity=False, use_space_weather=False
    )

    def sample(epochs):
        order = np.argsort(epochs)
        arc = state.to_arc([epochs[i] for i in order], force_model=forces)
        return arc.states_si[np.argsort(order)]

    tracking = _tracking(sample)
    with pytest.raises(ValueError, match="requires a ForceModel"):
        tc.fit_doppler_calibration(tracking, state, lag_bounds_s=(-5, 5))
    fit = tc.fit_doppler_calibration(
        tracking, state, lag_bounds_s=(-5, 5), force_model=forces
    )
    assert fit.timestamp_correction_s == pytest.approx(2.375, abs=0.02)
    assert fit.center_frequency_hz == pytest.approx(CENTER, abs=30_000)
    assert fit.sigma_hz == pytest.approx(SIGMA, abs=0.12)


def test_boundary_and_near_boundary_lag():
    tracking = _tracking(_tle_states)
    fit = tc.fit_doppler_calibration(tracking, TLE, lag_bounds_s=(0, 2))
    assert fit.timestamp_correction_s == 2
    assert fit.at_lag_bound
    assert fit.frequency_lag_covariance is None

    # This minimum is inside the leftmost interval of the 65-point lag grid.
    fit = tc.fit_doppler_calibration(tracking, TLE, lag_bounds_s=(2.36, 12))
    _assert_recovery(fit, 2.375)


@pytest.mark.parametrize("field", ["carrier_hz", "station"])
def test_mixed_receiver_configuration(field):
    tracking = _tracking(_tle_states)
    batch = tracking.batches[0]
    value = (
        NOMINAL + 1 if field == "carrier_hz" else replace(STATION, antenna_id="other")
    )
    tracking.batches[0] = replace(
        batch, samples=replace(batch.samples, **{field: value})
    )
    with pytest.raises(ValueError, match="one station and nominal carrier"):
        tc.fit_doppler_calibration(tracking, TLE, lag_bounds_s=(-5, 5))


@pytest.mark.parametrize(
    ("epochs_s", "rank"),
    [([0] * 8, 1), ([0, 20] * 4, 2)],
)
def test_rank_deficient_geometry(epochs_s, rank):
    tracking = tc.TrackingData(UUID(int=42))
    epochs = _epochs(epochs_s)
    samples = tc.ContactSamples(UUID(int=1), STATION, epochs, NOMINAL)
    readings = CENTER * _doppler_factor(epochs, _tle_states(epochs))
    readings += np.arange(len(epochs), dtype=float)
    tracking.add_doppler(samples, readings, sigma_hz=1.0)
    with pytest.raises(tc.RankDeficientError, match=f"rank {rank} for 3"):
        tc.fit_doppler_calibration(tracking, TLE, lag_bounds_s=(-5, 5))


@pytest.mark.parametrize("lag", [0.0, 0.738291])
def test_zero_residual_variance(lag):
    tracking = _tracking(_tle_states, lag=lag, sigma=0)
    with pytest.raises(tc.FitError, match="zero residual variance"):
        tc.fit_doppler_calibration(tracking, TLE, lag_bounds_s=(-5, 5))
