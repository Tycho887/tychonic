"""System checks for GNSS verification, persistent ephemerides and orbit differences."""

import csv
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

import numpy as np
import pytest
import satkit
import tychonic as tc

KEY = UUID(int=129)
T0 = datetime(2024, 1, 1, 12, tzinfo=UTC)
X = np.array([7e6, 0, 0, 0, 7400, 0.0])
F = tc.ForceModel(use_space_weather=False)
P = np.diag([1e4] * 3 + [1.0] * 3)


def t(s):
    return (T0 + timedelta(seconds=s)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def state(x=X, cov=None):
    return tc.StateEstimate(t(0), x[:3], x[3:], covariance=cov)


def fixes(times, values, cov, **kwargs):
    values = np.asarray(values)
    return tc.GnssFixBatch(
        spacecraft_id=KEY,
        fix_ids=[f"fix-{i}" for i in range(len(times))],
        epochs=times,
        frame="GCRF",
        position_m=values[:, :3],
        velocity_m_s=values[:, 3:] if values.shape[1] == 6 else None,
        covariance=cov,
        **kwargs,
    )


def fit(batch, seed=None):
    return tc.ODProblem(
        batch,
        initial_guess=state() if seed is None else seed,
        force_model=F,
        profile=tc.CalibratedLM(),
    ).solve()


def test_full_state_mean_covariance_and_rank():
    noise = P * 0.01
    noise[0, 3] = noise[3, 0] = 0.3
    a = X + [18, 12, -7, 0.01, 0.06, -0.02]
    b = X + [12, -18, 10, 0.09, -0.03, 0.05]
    batch = fixes([t(0)] * 2, [a, b], noise)
    result = fit(batch)
    orbital = result.estimate.orbital_marginal()
    np.testing.assert_allclose(orbital.state_si, (a + b) / 2, rtol=0, atol=1e-7)
    np.testing.assert_allclose(orbital.covariance_si, noise / 2, atol=1e-11)
    residual = batch.residuals_against(tc.EstimateArc.from_estimates([result.estimate]))
    np.testing.assert_allclose(residual.residuals_si[0], (a - b) / 2, atol=1e-7)
    assert result.rank == 6
    with pytest.raises(tc.RankDeficientError) as exc:
        fit(fixes([t(0)], [X[:3]], np.eye(3)))
    assert (exc.value.rank, exc.value.parameters) == (3, 6)
    with pytest.raises(ValueError):
        fixes([t(0)], [X], -np.eye(6))


def test_itrf_time_velocity_and_full_covariance():
    # Construct the analytic state Jacobian from two independent rotation matrices.
    epoch = satkit.time.from_rfc3339(t(0))
    rot = satkit.frametransform.qitrf2gcrf(epoch).to_rotation_matrix()
    polar = satkit.frametransform.qitrf2tirs(epoch).to_rotation_matrix()
    omega = 7.292115e-5
    cross = np.array([[0, -omega, 0], [omega, 0, 0], [0, 0, 0]])
    transform = np.block(
        [[rot, np.zeros((3, 3))], [rot @ polar.T @ cross @ polar, rot]]
    )
    y = np.array([6.8e6, 1e6, -2e5, -100, 7100, 400.0])
    p = np.diag([9, 16, 25, 0.0004, 0.0001, 0.0009])
    p[1, 4] = p[4, 1] = 0.02
    batch = tc.GnssFixBatch.from_gps_week_seconds(
        [2295],
        [129618.0],
        spacecraft_id=KEY,
        frame="ITRF",
        fix_ids=["one"],
        position_m=y[None, :3],
        velocity_m_s=y[None, 3:],
        covariance=p,
    )
    assert batch.epochs == (t(0),)
    expected = transform @ y
    result = fit(batch, state(expected)).estimate.orbital_marginal()
    np.testing.assert_allclose(result.state_si, expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(
        result.covariance_si, transform @ p @ transform.T, atol=1e-10, rtol=1e-9
    )


def test_hermite_and_rtn_differentials(tmp_path):
    def cubic(s):
        return np.array([7e6 + 3 * s**3, 7000 * s, s * s, 9 * s * s, 7000, 2 * s])

    reference = tc.EstimateArc([t(0), t(6)], [cubic(0), cubic(6)])
    times = [-2, 0, 2, 3, 6, 7]
    offset = np.array([8, -6, 2, 1, 2, 3])
    candidate = tc.EstimateArc(
        [t(i) for i in times], [cubic(i) + offset for i in times]
    )
    with pytest.raises(ValueError, match="grids"):
        _ = candidate - reference
    diff = candidate.difference(reference, align="reference_to_candidate")
    assert diff.excluded_epochs == (t(-2), t(7))
    assert diff.interpolated == (False, True, True, False)
    np.testing.assert_allclose(
        diff.velocity_m_s, np.tile(offset[3:], (4, 1)), atol=1e-10
    )
    np.testing.assert_allclose(diff.position_m, np.tile(offset[:3], (4, 1)), atol=1e-10)
    np.testing.assert_allclose(diff.position_rtn_m[0], offset[:3])
    np.testing.assert_allclose(diff.velocity_rtn_m_s[0], offset[3:])
    assert diff.statistics()["count"] == 4
    assert diff.statistics()["position_m"]["rms_3d"] == pytest.approx(
        np.linalg.norm(offset[:3])
    )
    assert (reference - reference).position_norm_m.max() == 0
    one = candidate.at(t(2)) - reference.at(t(2))
    assert one.epochs == (t(2),)
    path = tmp_path / "difference.csv"
    diff.to_csv(path)
    with path.open() as source:
        assert next(csv.DictReader(source))["sign"] == "candidate_minus_reference"
    assert diff.to_polars().height == 4
    with pytest.raises(ValueError, match="outside"):
        reference.at(t(7))
    with pytest.raises(ValueError, match="coverage"):
        candidate.difference(
            tc.EstimateArc([t(30)], [X]), align="reference_to_candidate"
        )


def test_sparse_and_dense_oem_round_trip(tmp_path):
    path = tmp_path / "orbit.oem"
    metadata = dict(object_name="T", object_id="2024-001A", originator="verification")
    seed = state(cov=P)
    times = [t(-30), t(30)]
    path.write_text(seed.to_oem(times, force_model=F, **metadata))
    arc = tc.EstimateArc.from_oem(path)
    assert set(arc.covariances) == {t(0)}
    assert arc.at(times[0]).covariance is None
    recovered = tc.StateEstimate.from_oem(path, at=t(0))
    np.testing.assert_allclose(recovered.covariance, P)
    arc.write_oem(path)
    again = tc.EstimateArc.from_oem(path)
    assert again.object_id == metadata["object_id"]
    assert set(again.covariances) == {t(0)}
    dense = seed.to_arc(times, force_model=F)
    dense.write_oem(path, **metadata)
    again = tc.EstimateArc.from_oem(path)
    np.testing.assert_allclose(dense.states_si, again.states_si, rtol=2e-16)
    for epoch in times:
        np.testing.assert_allclose(dense.covariances[epoch], again.covariances[epoch])
    path.write_text(path.read_text().replace("TIME_SYSTEM = UTC", "TIME_SYSTEM = TAI"))
    with pytest.raises(ValueError, match="Earth/GCRF/UTC"):
        tc.EstimateArc.from_oem(path)


@pytest.mark.parametrize("bias", [False, True])
def test_gnss_ekf_outliers_history_and_resume(tmp_path, bias):
    cat = tc.EnsembleFilter.ekf(
        force_model=F, estimate_doppler_bias=bias, retain_history=True, gate=25
    )
    cat.add_spacecraft(
        KEY, state(cov=P), bias_prior_hz=tc.GaussianPrior(0, 3) if bias else None
    )
    times = [t(12), t(0), t(12), t(90)]
    truth = state().to_arc([t(0), t(12), t(90)], force_model=F)
    samples = np.array([truth.at(e).position_m for e in times])
    samples[0, 0] += 100000
    batch = fixes(times, samples, np.eye(3) * 4)
    updates = cat.update_gnss(batch)
    assert [u.row_index for u in updates] == [1, 0, 2, 3]
    assert [u.accepted for u in updates] == [True, False, True, True]
    saved = cat.checkpoint(KEY)
    resumed = tc.EnsembleFilter.ekf(
        force_model=F, estimate_doppler_bias=bias, retain_history=True, gate=25
    )
    resumed.restore(saved)
    for c in (cat, resumed):
        c.predict_to(t(95))
    steps = cat.smooth(KEY)
    arc = tc.EstimateArc.from_smoothed(steps)
    assert arc.epochs == (t(0), t(12), t(90), t(95))
    np.testing.assert_array_equal(
        steps[-1].estimate.covariance, cat.get_state(KEY).covariance
    )
    np.testing.assert_array_equal(
        arc.states_si, tc.EstimateArc.from_smoothed(resumed.smooth(KEY)).states_si
    )
    assert [s.readings for s in steps] == [s.readings for s in resumed.smooth(KEY)]
    residuals = batch.residuals_against(arc, updates=updates)
    assert residuals.residuals_si.shape == (4, 3)
    assert residuals.to_polars()["accepted"].to_list() == [False, True, True, True]
    residuals.to_csv(tmp_path / "fixes.csv")
    assert "innovation_x_m" in (tmp_path / "fixes.csv").read_text()
    with pytest.raises(ValueError) as exc:
        resumed.update_gnss(batch)
    assert exc.value.last_processed_reading == saved.last_processed_reading


def test_read_version_one_rf_checkpoint():
    cat = tc.EnsembleFilter.ekf(force_model=F, retain_history=True)
    cat.add_spacecraft(KEY, state(cov=P), bias_prior_hz=tc.GaussianPrior(0, 1))
    saved = cat.checkpoint(KEY)
    payload = json.loads(saved.payload)
    del payload["settings"]["estimate_doppler_bias"]
    resumed = tc.EnsembleFilter.ekf(force_model=F, retain_history=True)
    resumed.restore(replace(saved, version=1, payload=json.dumps(payload).encode()))
    np.testing.assert_array_equal(
        resumed.get_state(KEY).covariance, cat.get_state(KEY).covariance
    )


@pytest.mark.parametrize("bias", [False, True])
def test_interleaved_ground_and_gnss_on_one_entry(bias):
    cat = tc.EnsembleFilter.ekf(
        force_model=F, estimate_doppler_bias=bias, retain_history=True
    )
    cat.add_spacecraft(
        KEY, state(cov=P), bias_prior_hz=tc.GaussianPrior(0, 10) if bias else None
    )
    # The first GNSS reading cannot directly move an independent bias.
    cat.update_gnss(fixes([t(0)], [X[:3] + 1], np.eye(3)))
    assert cat.get_state(KEY).doppler_bias_hz == (0.0 if bias else None)
    rf = tc.TrackingData(KEY)
    samples = tc.ContactSamples(
        UUID(int=4),
        tc.GroundStation("site", 0, 0, 0),
        [t(0)],
        carrier_hz=1e9,
        observation_ids=["doppler"],
    )
    rf.add_doppler(samples, np.array([1000.0]), sigma_hz=1e5)
    cat.update(rf)
    saved = cat.checkpoint(KEY)
    resumed = tc.EnsembleFilter.ekf(
        force_model=F, estimate_doppler_bias=bias, retain_history=True
    )
    resumed.restore(saved)
    later = fixes(
        [t(7)], [state().to_arc([t(7)], force_model=F).states_si[0]], np.eye(6)
    )
    assert cat.update_gnss(later) == resumed.update_gnss(later)
    a, b = cat.smooth(KEY), resumed.smooth(KEY)
    assert len(a[0].readings) == 2
    assert [s.readings for s in a] == [s.readings for s in b]
    np.testing.assert_array_equal(a[0].estimate.covariance, b[0].estimate.covariance)
    np.testing.assert_array_equal(a[-1].estimate.position_m, b[-1].estimate.position_m)


def test_noisy_position_fixes_improve_against_known_orbit():
    times = [t(s) for s in (0, 3, 11, 18, 35, 48, 76, 90, 120)]
    truth = state().to_arc(times, force_model=F)
    rng = np.random.default_rng(25)
    error = rng.normal(0, 5, (len(times), 3))
    batch = fixes(times, truth.states_si[:, :3] + error, np.eye(3) * 25)
    cat = tc.EnsembleFilter.ekf(
        force_model=F, estimate_doppler_bias=False, retain_history=True
    )
    seed = state(X + [12, -7, 9, 0.07, -0.05, 0.02], P)
    cat.add_spacecraft(KEY, seed)
    cat.update_gnss(batch)
    arc = tc.EstimateArc.from_smoothed(cat.smooth(KEY))
    raw_rms = np.sqrt(np.mean(np.sum(error**2, axis=1)))
    assert (arc - truth).statistics()["position_m"]["rms_3d"] < raw_rms
    np.testing.assert_array_equal(
        arc.states_si[-1], cat.get_state(KEY).orbital_marginal().state_si
    )
