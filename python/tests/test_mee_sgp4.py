from dataclasses import replace
from uuid import UUID

import numpy as np
import pytest
import satkit as sk
import tychonic as tc

_LINES = (
    "1 25544U 98067A   24356.58519896  .00014389  00000-0  25222-3 0  9992",
    "2 25544  51.6403 106.8969 0007877   6.1421 113.2479 15.50801739487617",
)
_RF = 2.23e9
_SITE = tc.GroundStation("gs", 48.5, -111, 400)
_BIAS = {UUID(int=1): 19.0, UUID(int=2): -3.5}


def _observables(source, epochs):
    """Independent SGP4 and topocentric projection in Satkit's Python API."""
    site = sk.itrfcoord(
        latitude_deg=_SITE.latitude_deg,
        longitude_deg=_SITE.longitude_deg,
        altitude=_SITE.altitude_m,
    )
    velocity = np.cross([0, 0, sk.consts.omega_earth], site.vector)
    times = [sk.time.from_rfc3339(t) for t in epochs]
    rs, vs = sk.sgp4(source, times)
    rows = []
    for t, r, v in zip(times, rs, vs, strict=True):
        q = sk.frametransform.qitrf2gcrf_approx(t)
        r, v = sk.frametransform.transform_state(sk.frame.TEME, sk.frame.GCRF, t, r, v)
        los = r - q * site.vector
        rate = los @ (v - q * velocity) / np.linalg.norm(los)
        east, north, up = (q * site.qenu2itrf).conj() * los
        rows.append(
            [
                -_RF * rate / 299792458,
                np.arctan2(east, north),
                np.arctan2(up, np.hypot(east, north)),
            ]
        )
    return np.array(rows)


def _data(truth):
    data = tc.TrackingData(UUID(int=42))
    origin = sk.time.from_rfc3339(truth["EPOCH"]).to_unixtime()
    for index, (contact, bias) in enumerate(_BIAS.items()):
        epochs = [
            sk.time.from_unixtime(origin + index * 21600 + i * 30).to_rfc3339()
            for i in range(16)
        ]
        samples = tc.ContactSamples(contact, _SITE, epochs, carrier_hz=_RF)
        hz, az, el = _observables(truth, epochs).T
        if index == 0:
            lower = np.array([[2, 0, 0], [0.001, 0.003, 0], [0, -0.001, 0.002]])
            data.add_joint(
                tc.ObservationBatch(
                    samples=samples,
                    doppler_hz=hz + bias,
                    azimuth_rad=az,
                    elevation_rad=el,
                    covariance=lower @ lower.T,
                )
            )
        else:
            data.add_doppler(samples, hz + bias, sigma_hz=1.0)
            data.add_joint(
                tc.ObservationBatch(
                    samples=tc.ContactSamples(contact, _SITE, epochs[::2]),
                    azimuth_rad=az[::2],
                    elevation_rad=el[::2],
                    covariance=np.diag([1e-5, 1e-5]),
                )
            )
    return data


def test_mixed_batches_tle_and_omm_seeds():
    tle = sk.TLE.from_lines(_LINES)[0]
    seed = tle.to_omm()
    truth = dict(
        seed,
        MEAN_MOTION=seed["MEAN_MOTION"] + 0.001,
        MEAN_ANOMALY=seed["MEAN_ANOMALY"] - 0.1,
        INCLINATION=seed["INCLINATION"] + 0.01,
    )
    data = _data(truth)
    opts = tc.MeeFitOptions(
        active_elements=("h", "k", "n", "L"), fixed_bias_hz={UUID(int=1): 19.0}
    )
    fit = tc.fit_mee_sgp4(data, seed=_LINES, options=opts)
    catalogue_seed = dict(
        seed, TLE_LINE2=_LINES[1], CX_X=0.123, PERIOD=93.0, OBJECT_TYPE="PAYLOAD"
    )
    fit_omm = tc.fit_mee_sgp4(data, seed=catalogue_seed, options=opts)
    assert fit_omm.corrected_omm["OBJECT_TYPE"] == "PAYLOAD"
    assert {"TLE_LINE2", "CX_X", "PERIOD"}.isdisjoint(fit_omm.corrected_omm)
    assert fit.rank == 5
    assert not fit.rank_deficient
    assert fit.iterations > 0
    assert fit.parameter_names == ("h", "k", "n", "L", f"bias_hz:{UUID(int=2).hex}")
    assert fit.whitened_rss < 1e-12
    assert fit.contact_bias_hz == pytest.approx(_BIAS, abs=1e-6)
    assert fit.corrected_omm["INCLINATION"] == pytest.approx(truth["INCLINATION"])
    np.testing.assert_allclose(fit.covariance, fit_omm.covariance, rtol=1e-7)
    np.linalg.cholesky(fit.covariance)
    assert fit.to_tle() == fit_omm.to_tle()
    batch = data.batches[0]
    predicted = _observables(fit.corrected_omm, batch.samples.epochs)
    np.testing.assert_allclose(
        predicted[:, 0] + 19, batch.doppler_hz, atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(predicted[:, 1], batch.azimuth_rad, atol=1e-10)


def test_noisy_fit_and_weak_geometry():
    tle = sk.TLE.from_lines(_LINES)[0]
    data = _data(tle.to_omm())
    batch = data.batches[0]
    rng = np.random.default_rng(1234)
    lower = np.linalg.cholesky(batch.covariance)
    noise = rng.standard_normal((len(batch.doppler_hz), 3)) @ lower.T
    noisy = tc.TrackingData(data.spacecraft_id)
    noisy.add_joint(
        replace(
            batch,
            doppler_hz=batch.doppler_hz + noise[:, 0],
            azimuth_rad=batch.azimuth_rad + noise[:, 1],
            elevation_rad=batch.elevation_rad + noise[:, 2],
        )
    )
    fit = tc.fit_mee_sgp4(noisy, seed=_LINES)
    assert fit.rank == 3
    rows = _observables(fit.corrected_omm, batch.samples.epochs)
    rows[:, 0] += fit.contact_bias_hz[batch.samples.contact_id]
    b = noisy.batches[0]
    residual = rows - np.column_stack([b.doppler_hz, b.azimuth_rad, b.elevation_rad])
    white = np.linalg.solve(lower, residual.T)
    assert fit.whitened_rss == pytest.approx(np.sum(white**2), rel=1e-8)

    weak = tc.TrackingData(data.spacecraft_id)
    sample = tc.ContactSamples(
        UUID(int=1), _SITE, batch.samples.epochs[:1], carrier_hz=_RF
    )
    weak.add_doppler(sample, batch.doppler_hz[:1], sigma_hz=1)
    result = tc.fit_mee_sgp4(weak, seed=_LINES)
    assert result.rank_deficient and result.rank == 1
    assert result.covariance is None


@pytest.mark.parametrize(
    "opts",
    [
        tc.MeeFitOptions(active_elements=()),
        tc.MeeFitOptions(active_elements=("L", "L")),
        tc.MeeFitOptions(active_elements=("p",)),
        tc.MeeFitOptions(rcond=1),
        tc.MeeFitOptions(fixed_bias_hz={UUID(int=7): 0.0}),
    ],
)
def test_invalid_configuration(opts):
    data = _data(sk.TLE.from_lines(_LINES)[0].to_omm())
    with pytest.raises(ValueError):
        tc.fit_mee_sgp4(data, seed=_LINES, options=opts)


def _noisy_batch(batch, rng):
    channels = [
        name
        for name in ("doppler_hz", "azimuth_rad", "elevation_rad")
        if getattr(batch, name) is not None
    ]
    noise = rng.normal(size=(len(batch.samples.epochs), len(channels)))
    noise = noise @ np.linalg.cholesky(batch.covariance).T
    return replace(
        batch,
        **{name: getattr(batch, name) + noise[:, j] for j, name in enumerate(channels)},
    )


@pytest.mark.parametrize(
    "active",
    [
        ("n", "L"),
        ("n", "h", "k", "L"),
        ("n", "f", "g", "h", "k", "L", "bstar"),
    ],
)
def test_noisy_multi_pass_convergence(active):
    seed = sk.TLE.from_lines(_LINES)[0].to_omm()
    data = _data(seed)
    rng = np.random.default_rng(1)
    noisy = tc.TrackingData(data.spacecraft_id)
    for b in data.batches:
        noisy.add_joint(_noisy_batch(b, rng))
    fit = tc.fit_mee_sgp4(
        noisy, seed=seed, options=tc.MeeFitOptions(active_elements=active)
    )
    assert fit.rank == len(active) + 2
    assert 10 < fit.whitened_rss < 120


def test_iteration_limit_and_unsupported_observations():
    seed = sk.TLE.from_lines(_LINES)[0].to_omm()
    data = _data(seed)
    with pytest.raises(tc.FitError, match="iteration limit"):
        tc.fit_mee_sgp4(
            data,
            seed=dict(seed, MEAN_ANOMALY=seed["MEAN_ANOMALY"] + 1),
            options=tc.MeeFitOptions(max_iterations=1),
        )
    with pytest.raises(tc.FitError, match="Unsupported MEAN_ELEMENT_THEORY: DSST"):
        tc.fit_mee_sgp4(data, seed=dict(seed, MEAN_ELEMENT_THEORY="DSST"))
    batch = data.batches[0]
    data.add_phase_difference(
        batch.samples,
        np.zeros(len(batch.doppler_hz)),
        sigma_rad=0.01,
        baseline_enu_m=np.array([1.0, 0, 0]),
    )
    with pytest.raises(ValueError, match="Doppler and azimuth/elevation"):
        tc.fit_mee_sgp4(data, seed=seed)


def test_rcond_changes_rank_on_an_overdetermined_arc():
    record = sk.TLE.from_lines(_LINES)[0].to_omm()
    data = _data(record)
    opts = tc.MeeFitOptions(fixed_bias_hz=_BIAS)
    full = tc.fit_mee_sgp4(data, seed=record, options=opts)
    assert full.rank == 2
    cutoff = (1.0 + full.singular_values[1] / full.singular_values[0]) / 2.0
    truncated = tc.fit_mee_sgp4(data, seed=record, options=replace(opts, rcond=cutoff))
    assert truncated.rank == 1
    assert truncated.covariance is None
    np.testing.assert_allclose(full.singular_values, truncated.singular_values)


def test_nearly_circular_equatorial_fit_crosses_zero_mean_longitude():
    seed = dict(
        sk.TLE.from_lines(_LINES)[0].to_omm(),
        ECCENTRICITY=1e-9,
        INCLINATION=0.0,
        RA_OF_ASC_NODE=40.0,
        ARG_OF_PERICENTER=10.0,
        MEAN_ANOMALY=309.99,
    )
    truth = dict(seed, MEAN_ANOMALY=310.02, MEAN_MOTION=seed["MEAN_MOTION"] + 0.001)
    fit = tc.fit_mee_sgp4(_data(truth), seed=seed)
    assert not fit.rank_deficient
    assert fit.whitened_rss < 1e-12
    assert fit.corrected_omm["MEAN_ANOMALY"] == pytest.approx(310.02, abs=1e-8)
    assert fit.corrected_omm["INCLINATION"] == 0.0
    assert fit.corrected_omm["ECCENTRICITY"] == 1e-9
