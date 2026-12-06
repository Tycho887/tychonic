"""Release checks through the high-level API and installed native module."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
import satkit
import tychonic as tc

FIXTURE = json.loads((Path(__file__).parent / "data/two_contacts.json").read_text())
KEY = UUID(int=7)
# Both Rust reference generators use a fixed atmosphere for these synthetic passes.
FORCES = tc.ForceModel(
    fixed_drag_m2_kg=FIXTURE["fixed_drag_m2_kg"], use_space_weather=False
)
COLUMNS = (
    "doppler_hz",
    "phase_difference_rad",
    "differential_doppler_hz",
    "azimuth_rad",
    "elevation_rad",
)


def job(start, stop):
    result = tc.JobData(KEY)
    for contact, group in groupby(
        FIXTURE["observations"][start:stop], lambda row: row["contact_id"]
    ):
        readings = list(group)

        def column(name):
            return np.array([r[name] for r in readings])

        site = readings[0]["station"]
        station = tc.GroundStation(
            readings[0]["antenna_id"], site["lat_deg"], site["lon_deg"], site["alt_m"]
        )
        samples = tc.ContactSamples.from_unix_seconds(
            UUID(contact),
            station,
            column("epoch_unix_s"),
            carrier_hz=FIXTURE["carrier_hz"],
            observation_ids=column("observation_id"),
        )
        result.add_joint(
            tc.ObservationBatch(
                samples=samples,
                phase_baseline_enu_m=column("baseline_enu_m"),
                differential_baseline_enu_m=column("baseline_enu_m"),
                covariance=column("measurement_covariance"),
                **{k: column(k) for k in COLUMNS},
            )
        )
    return result


def problem(history):
    guess = np.array(FIXTURE["initial_state_gcrf"])
    seed = tc.StateEstimate("2024-01-01T12:00:00.250000Z", guess[:3], guess[3:])
    opts = {
        k: FIXTURE[k]
        for k in (
            "max_iterations",
            "gradient_tolerance",
            "step_tolerance",
            "cost_tolerance",
        )
    }
    return tc.ODProblem(
        history, initial_guess=seed, profile=tc.CalibratedLM(**opts), force_model=FORCES
    )


def catalogue(**kwargs):
    return tc.EnsembleFilter.ekf(force_model=FORCES, retain_history=True, **kwargs)


def test_batch_to_live_resume():
    history = job(0, 39)
    task = problem(history)
    at_seed = task.solve()
    assert at_seed.output_epoch == task.initial_guess.epoch
    assert at_seed.last_contributing_epoch == "2024-01-01T12:05:04.250000Z"
    assert at_seed.output_epoch != at_seed.last_contributing_epoch
    result = task.solve(output_epoch=at_seed.last_contributing_epoch)
    assert (
        result.output_epoch
        == result.last_contributing_epoch
        == at_seed.last_contributing_epoch
    )
    marginal = result.estimate.orbital_marginal()
    assert marginal.state_si.shape == (6,)
    native = json.loads(
        (Path(__file__).parent / "data/handoff_reference.json").read_text()
    )
    np.testing.assert_allclose(
        marginal.state_si, native["published_state"], rtol=1e-7, atol=0.02
    )
    np.testing.assert_allclose(
        marginal.covariance_si,
        np.array(native["published_covariance"]).reshape(6, 6),
        rtol=1e-4,
        atol=1e-7,
    )
    publication = marginal.covariance_si * 1e-6
    np.linalg.cholesky(publication)
    np.testing.assert_allclose(publication * 1e6, result.estimate.covariance)
    assert 6000 < np.linalg.norm(marginal.state_si[:3] * 1e-3) < 8000
    running = catalogue()
    running.add_spacecraft(
        KEY,
        result.estimate,
        bias_prior_hz=tc.GaussianPrior(-0.5, 5.0),
        last_contributing_epoch=result.last_contributing_epoch,
    )
    restored = catalogue()
    restored.restore(running.checkpoint(KEY))
    held = job(39, 42)
    assert running.update(held) == restored.update(held)
    saved = running.checkpoint(KEY)
    assert saved.last_contributing_epoch == held.batches[0].samples.epochs[-1]
    assert saved.last_accepted_observation == saved.last_processed_reading
    resumed = restored.checkpoint(KEY)
    assert resumed.last_contributing_epoch == saved.last_contributing_epoch
    assert resumed.last_processed_reading == saved.last_processed_reading
    assert resumed.last_accepted_observation == saved.last_accepted_observation
    state = restored.get_state(KEY)
    assert np.any(state.covariance[:6, 6] != 0)
    np.testing.assert_allclose(
        state.covariance,
        np.array(native["final_covariance"]).reshape(7, 7),
        rtol=1e-4,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.r_[state.position_m, state.velocity_m_s, state.doppler_bias_hz],
        native["final_state"],
        rtol=1e-7,
        atol=0.02,
    )
    np.testing.assert_array_equal(state.covariance, running.get_state(KEY).covariance)
    # Resume again from a nonempty retained history.
    again = catalogue()
    again.restore(saved)
    for a, b in zip(again.smooth(KEY), restored.smooth(KEY), strict=True):
        assert a.readings == b.readings and a.estimate.epoch == b.estimate.epoch
        np.testing.assert_array_equal(a.estimate.covariance, b.estimate.covariance)
        np.testing.assert_array_equal(a.estimate.position_m, b.estimate.position_m)
        assert a.estimate.doppler_bias_hz == b.estimate.doppler_bias_hz


def test_prior_and_gating():
    task = problem(job(0, 1))
    with pytest.raises(tc.RankDeficientError) as failure:
        task.solve()
    assert failure.value.rank < failure.value.parameters == 6
    P = np.diag([100, 100, 100, 0.1, 0.1, 0.1])
    P[0, 3] = P[3, 0] = 0.3
    fit = replace(
        task, weighted_prior=replace(task.initial_guess, covariance=P)
    ).solve()
    assert fit.used_weighted_prior and fit.covariance_method == "gaussian_posterior"
    cat = catalogue(gate=0)
    cat.add_spacecraft(
        KEY,
        fit.estimate,
        bias_prior_hz=tc.GaussianPrior(1, 3),
        last_contributing_epoch=fit.last_contributing_epoch,
    )
    (update,) = cat.update(job(1, 2))
    assert not update.accepted
    saved = cat.checkpoint(KEY)
    assert saved.last_accepted_observation is None
    assert saved.last_processed_reading == update.reading
    assert saved.last_contributing_epoch == fit.last_contributing_epoch
    assert saved.estimate_epoch == update.reading.epoch


def test_exports(tmp_path):
    observations = job(0, 3)
    batch = observations.batches[0]
    (path,) = observations.export_to_ccsds_tdm(
        tmp_path,
        originator="Telemetry",
        creation_epoch=batch.samples.epochs[0],
        spacecraft_participant="SAT",
        antenna_participants={"antenna-0": "GS"},
    )
    entries = [
        line.split()
        for line in path.read_text().splitlines()
        if line.startswith("DOPPLER_INSTANTANEOUS")
    ]
    np.testing.assert_allclose(
        [float(e[-1]) for e in entries],
        batch.doppler_hz * (-299792.458 / FIXTURE["carrier_hz"]),
    )
    seed = problem(observations).initial_guess
    text = seed.to_oem(
        batch.samples.epochs,
        force_model=FORCES,
        object_name="SAT",
        object_id="1999-001A",
        originator="Telemetry",
    )
    state = np.fromstring(
        text.split("META_STOP\n")[1].splitlines()[0].split(" ", 1)[1], sep=" "
    )
    np.testing.assert_allclose(state[:3], seed.position_m / 1000)
    assert "COVARIANCE_START" not in text


@pytest.mark.parametrize("offsets", [(-2, -1), (-1, 0), (-1, 1), (0, 1), (1, 2)])
def test_oem_covariance_at_estimate_epoch(offsets):
    seed = problem(job(0, 3)).initial_guess
    # Include cross terms and both non-orbital axes.
    basis = np.arange(1, 65, dtype=float).reshape(8, 8)
    covariance = basis @ basis.T + np.eye(8)
    seed = replace(seed, drag_m2_kg=0.02, doppler_bias_hz=5.0, covariance=covariance)
    at = datetime.fromisoformat(seed.epoch)
    epochs = [(at + timedelta(seconds=dt)).isoformat() for dt in offsets]
    text = seed.to_oem(
        epochs,
        force_model=FORCES,
        object_name="SAT",
        object_id="1998-067A",
        originator="Telemetry",
    )
    blocks = text.split("COVARIANCE_START\n")
    if not offsets[0] <= 0 <= offsets[1]:
        assert len(blocks) == 1
        return
    _, block = blocks
    epoch, frame, *rows, stop = block.splitlines()
    assert epoch == "EPOCH = " + seed.epoch.removesuffix("Z")
    assert frame == "COV_REF_FRAME = GCRF"
    assert stop == "COVARIANCE_STOP"
    assert len(rows) == 6
    for i, row in enumerate(rows):
        np.testing.assert_allclose(
            np.fromstring(row, sep=" ") * 1e6, covariance[i, : i + 1]
        )


def test_tle_prior_and_acquisition(reference):
    d = reference["acquisition"]
    tle = tuple(d["tle"].strip().splitlines()[-2:])
    model = tc.TleAgeUncertainty(
        sigma_at_epoch=(100, 200, 300, 1, 2, 3), sigma_growth_per_day=(1,) * 6
    )
    seed = tc.StateEstimate.from_tle(tle, at=d["start"], uncertainty=model)
    assert seed.tle_initialization.uncertainty.version == 1
    np.linalg.cholesky(seed.covariance)
    setup = tc.SearchSetup(
        tc.GroundStation("site", *d["station"]),
        d["start"],
        horizon=2,
        beam_width=5,
        candidate_count=5,
        search_duration_s=18,
    )
    finder = tc.SatFinder.from_tle(
        tle, setup=setup, n_particles=8, rng=np.random.default_rng(17)
    )
    assert len(finder.plan().actions) > 0
    finder.observe(acquired=True)
    assert finder.read_state().status == "acquired"


def test_ukf_carrier_checkpoint_and_replacement(reference):
    data = reference["tca"]
    tle = tuple(data["tle"].strip().splitlines()[-2:])
    noise = tc.TleProcessNoise(
        offset_psd_s2_s=0.01,
        bias_psd_hz2_s=0.04,
        max_offset_sigma_s=60,
        max_bias_sigma_hz=200,
    )
    seed = tc.TleCorrection(
        tle,
        data["start"],
        epoch_offset_s=0,
        doppler_bias_hz=-7,
        covariance=np.array([[400.0, 5.0], [5.0, 100.0]]),
    )

    def catalogue():
        return tc.EnsembleFilter.tle_epoch_ukf(noise=noise)

    cat = catalogue()
    cat.add_spacecraft(KEY, seed)
    restored = catalogue()
    restored.restore(cat.checkpoint(KEY))
    for i, reading in enumerate(data["readings"][:2]):
        carrier = (2.23 + i) * 1e9
        rr, az, el = reading["values"]
        single = tc.JobData(KEY)
        sample = tc.ContactSamples(
            UUID(int=i + 1),
            tc.GroundStation("gs", 40, -75, 100),
            [reading["time"]],
            carrier_hz=carrier,
            observation_ids=[str(i)],
        )
        sigma = np.array([2.0, 0.01, 0.02])
        P = np.outer(sigma, sigma) * (0.1 + 0.9 * np.eye(3))
        single.add_joint(
            tc.ObservationBatch(
                samples=sample,
                covariance=P,
                doppler_hz=np.array([-rr * carrier / 299792458.0]),
                azimuth_rad=[az],
                elevation_rad=[el],
            )
        )
        assert cat.update(single) == restored.update(single)
    before = cat.get_state(KEY)
    cat.replace_tle(
        KEY, tle, epoch=before.epoch, offset_prior_s=tc.GaussianPrior(0, 10)
    )
    after = cat.get_state(KEY)
    assert after.doppler_bias_hz == before.doppler_bias_hz
    assert after.covariance[0, 1] == 0
    assert after.covariance[1, 1] == before.covariance[1, 1]
    cat.predict_to("2025-12-21T14:07:41.315144Z")
    np.testing.assert_allclose(
        np.sqrt(np.diag(cat.get_state(KEY).covariance)), [60, 200]
    )


@pytest.mark.parametrize("offset_s", [0.0, 299.875])
def test_mean_elements_exports(reference, offset_s):
    data = reference["acquisition"]
    tle = tuple(data["tle"].strip().splitlines()[-2:])
    start = datetime.fromisoformat(data["start"]) + timedelta(seconds=offset_s)
    epoch = start.isoformat().replace("+00:00", "Z")
    uncertainty = tc.TleAgeUncertainty(
        sigma_at_epoch=(1,) * 6, sigma_growth_per_day=(0,) * 6
    )
    seed = tc.StateEstimate.from_tle(
        tle,
        at=epoch,
        uncertainty=uncertainty,
    )
    # A three-hour arc constrains the fit; a ten-minute arc can exhaust the solver.
    epochs = [
        (start + timedelta(minutes=(i - 30) * 3)).isoformat().replace("+00:00", "Z")
        for i in range(61)
    ]
    identity = dict(norad_catalog_id=25544, international_designator="1998-067A")
    options = identity if offset_s else {}
    exported = seed.to_tle(epochs, force_model=FORCES, **options)
    assert len(exported) == 2
    for line in exported:
        assert len(line) == 69
        checksum = sum(int(c) for c in line[:68] if c.isdigit()) + line[:68].count("-")
        assert int(line[-1]) == checksum % 10
    restored = tc.StateEstimate.from_tle(exported, at=epoch, uncertainty=uncertainty)
    assert np.linalg.norm(restored.position_m - seed.position_m) < 500
    omm = seed.to_omm(epochs, force_model=FORCES, **options)
    assert float(omm["MEAN_MOTION"]) > 0
    assert omm["TIME_SYSTEM"] == "UTC"
    assert omm["EPOCH"] == start.strftime("%Y-%m-%dT%H:%M:%S.%f")
    arc = seed.to_arc(epochs, force_model=FORCES)
    assert arc.to_tle(at=epoch, **options) == exported
    assert arc.to_omm(**options) == omm
    parsed = satkit.TLE.from_lines(exported)[0].to_omm()
    for product in (omm, parsed):
        assert product["NORAD_CAT_ID"] == (25544 if options else 0)
        assert product["OBJECT_ID"] == ("1998-067A" if options else "UNKNOWN")


def test_polars_and_optical_batches():
    data = job(0, 2)
    rf = data.batches[0]
    samples = replace(rf.samples, carrier_hz=None)
    data.add_joint(
        tc.ObservationBatch(
            samples=samples,
            azimuth_rad=rf.azimuth_rad,
            elevation_rad=rf.elevation_rad,
            covariance=np.array([[1e-8, 3e-9], [3e-9, 4e-8]]),
        )
    )
    table = data.to_polars()
    assert table.height == 4
    assert table["carrier_hz"].null_count() == 2
    assert table["observation_id"].to_list() == list(samples.observation_ids) * 2
    np.testing.assert_array_equal(
        np.array(table["covariance"].to_list()[0]), rf.covariance[0]
    )


@pytest.fixture
def contact_reference():
    reference = json.loads(
        (Path(__file__).parent / "data/contact_reference.json").read_text()
    )
    x = np.array(reference["truth"])
    seed = tc.StateEstimate(reference["epoch"], x[:3], x[3:6], drag_m2_kg=x[6])
    # The measured range rates include the known pass biases of the native fixture.
    data = tc.JobData(KEY)
    carrier = 2.23e9
    for contact, group in groupby(reference["rows"], lambda r: r["id"]):
        rows = list(group)
        site = tc.GroundStation(contact, *rows[0]["station"])
        samples = tc.ContactSamples(
            UUID(contact), site, [r["epoch"] for r in rows], carrier
        )
        data.add_joint(
            tc.ObservationBatch(
                samples=samples,
                doppler_hz=np.array([r["rate"] for r in rows]) * (-carrier / 299792458),
                azimuth_rad=[r["az"] for r in rows],
                elevation_rad=[r["el"] for r in rows],
                covariance=np.diag([(0.1 * carrier / 299792458) ** 2, 1e-6, 1e-6]),
            )
        )
    return data, seed, np.array(reference["biases"]) * (-carrier / 299792458)


def test_doppler_bias_and_constrained_profiles(contact_reference):
    data, seed, expected_bias = contact_reference
    for profile in (tc.ContactBiasFit(), tc.ConstrainedFit(full_fov_rad=0.0003)):
        fit = tc.ODProblem(
            data, initial_guess=seed, force_model=FORCES, profile=profile
        ).solve()
        np.testing.assert_allclose(
            fit.estimate.position_m, seed.position_m, atol=2, rtol=0
        )
        actual = [fit.contact_bias_hz[UUID(int=i)] for i in range(3)]
        np.testing.assert_allclose(actual, expected_bias, atol=0.05)
        if isinstance(profile, tc.ConstrainedFit):
            assert fit.estimate.covariance is None
            assert fit.max_pointing_violation_rad <= 1e-8
            assert fit.objective_cost == fit.whitened_rss / 2


def test_contact_numerical_failure_is_a_public_fit_error(
    contact_reference, monkeypatch
):
    from tychonic import _native

    data, seed, _ = contact_reference
    cause = _native.NumericalError("IRLS line search could not reduce the objective")

    def fail(*args, **kwargs):
        raise cause

    monkeypatch.setattr(_native, "contacts", fail)
    problem = tc.ODProblem(
        data,
        initial_guess=seed,
        force_model=FORCES,
        profile=tc.ContactBiasFit(loss="cauchy"),
    )
    with pytest.raises(tc.FitError, match="IRLS line search") as caught:
        problem.solve()
    assert caught.value.__cause__ is cause


@pytest.mark.parametrize(
    ("loss", "expected_cost"),
    [("l2", 400.0), ("huber", 76.0), ("cauchy", 4.0 * np.log1p(100.0))],
)
def test_constrained_pair_of_opposite_outliers(contact_reference, loss, expected_cost):
    data, seed, expected_bias = contact_reference
    batch = data.batches[0]
    samples = replace(batch.samples, epochs=[batch.samples.epochs[0]] * 2)
    sigma_hz = 0.1 * samples.carrier_hz / 299792458
    data.add_joint(
        tc.ObservationBatch(
            samples=samples,
            doppler_hz=batch.doppler_hz[0] + sigma_hz * np.array([-20.0, 20.0]),
            covariance=np.array([[sigma_hz**2]]),
        )
    )
    profile = tc.ConstrainedFit(full_fov_rad=0.0003, loss=loss, f_scale=2.0)
    fit = tc.ODProblem(
        data, initial_guess=seed, force_model=FORCES, profile=profile
    ).solve()
    assert fit.objective_cost == pytest.approx(expected_cost, abs=1e-4)
    assert fit.whitened_rss == pytest.approx(800.0, abs=1e-4)
    actual = [fit.contact_bias_hz[UUID(int=i)] for i in range(3)]
    np.testing.assert_allclose(actual, expected_bias, atol=0.05)
    assert fit.max_pointing_violation_rad <= 1e-8


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("loss", "l1"),
        ("f_scale", 0.0),
        ("f_scale", -1.0),
        ("f_scale", np.inf),
        ("f_scale", np.nan),
    ],
)
def test_constrained_rejects_invalid_loss_options(contact_reference, setting, value):
    data, seed, _ = contact_reference
    with pytest.raises(ValueError, match=setting):
        profile = tc.ConstrainedFit(full_fov_rad=0.0003, **{setting: value})
        tc.ODProblem(
            data, initial_guess=seed, force_model=FORCES, profile=profile
        ).solve()


@pytest.mark.parametrize(
    ("setting", "iterations"),
    [("gradient_tolerance", 0), ("step_tolerance", 1), ("cost_tolerance", 1)],
)
def test_contact_fit_applies_each_stopping_tolerance(setting, iterations):
    data = tc.TrackingData(KEY)
    for batch in job(0, 42).batches:
        data.add_joint(
            tc.ObservationBatch(
                samples=batch.samples,
                doppler_hz=batch.doppler_hz,
                azimuth_rad=batch.azimuth_rad,
                elevation_rad=batch.elevation_rad,
                covariance=np.diag([1.0, 1e-6, 1e-6]),
            )
        )
    # Each criterion alone must stop this fit inside a one-step budget.
    profile = tc.ContactBiasFit(max_iterations=1, **{setting: 1e20})
    result = replace(problem(data), profile=profile).solve()
    assert result.iterations == iterations
    assert len(result.contact_bias_hz) == 2
    assert result.covariance_method == "residual_scaled_schur"
    assert result.estimate.covariance.shape == (6, 6)


def test_rf_fit_and_propagated_output():
    data = job(0, 39)
    for i, b in enumerate(data.batches):
        data.batches[i] = replace(
            b,
            azimuth_rad=None,
            elevation_rad=None,
            differential_doppler_hz=None,
            differential_baseline_enu_m=None,
            covariance=np.diag([0.25, 1e-4]),
        )
    task = problem(data)
    prior = replace(task.initial_guess, covariance=np.diag([1e4] * 3 + [0.01] * 3))
    profile = tc.PassiveRFFit(
        frequency_offset_hz=tc.GaussianPrior(0, 2),
        phase_offset_rad=tc.GaussianPrior(0, 0.5),
        drift_correlation_s=40,
        drift_sigma_rad=0.03,
    )
    result = replace(task, profile=profile, weighted_prior=prior).solve(
        output_epoch=data.batches[-1].samples.epochs[-1]
    )
    assert result.rf_covariance.shape == (8, 8)
    assert result.phase_drift_rad.shape == (39,)
    assert tuple(result.rf_parameters)[-2:] == (
        "frequency_offset_hz",
        "phase_offset_rad",
    )
    np.testing.assert_array_equal(
        result.estimate.covariance, result.rf_covariance[:6, :6]
    )


def test_batch_tle_correction(reference):
    data = reference["tca"]
    tle = tuple(data["tle"].strip().splitlines()[-2:])
    readings = data["readings"]
    carrier = 2.23e9
    rr, az, el = np.array([r["values"] for r in readings]).T
    samples = tc.ContactSamples(
        KEY,
        tc.GroundStation("gs", 40, -75, 100),
        [r["time"] for r in readings],
        carrier_hz=carrier,
    )
    batch = tc.ObservationBatch(
        samples=samples,
        doppler_hz=-rr * carrier / 299792458.0,
        azimuth_rad=az,
        elevation_rad=el,
        covariance=np.diag([4.0, 1e-4, 4e-4]),
    )
    tracking = tc.TrackingData(KEY)
    assert tc.TrackingData is tc.JobData
    tracking.add_joint(batch)
    fit = tc.fit_tle_correction(tracking, reference_tle=tle, epoch=data["start"])
    assert fit.covariance_order == (
        "epoch_offset_s",
        "epoch_offset_rate_s_s",
        "doppler_bias_hz",
    )
    np.linalg.cholesky(fit.covariance)
    assert fit.epoch_offset_s == pytest.approx(5.0, abs=1e-4)
    assert fit.epoch_offset_rate_s_s == pytest.approx(0.0, abs=1e-6)
    assert fit.doppler_bias_hz == pytest.approx(-17 * carrier / 299792458, abs=1e-3)

    # Near a noisy minimum, changing the offset by less than one microsecond
    # can produce exactly the same SGP4 predictions.
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(len(readings), 3)) * [2.0, 0.01, 0.02]
    noisy = tc.TrackingData(KEY)
    noisy.add_joint(
        replace(
            batch,
            doppler_hz=batch.doppler_hz + noise[:, 0],
            azimuth_rad=az + noise[:, 1],
            elevation_rad=el + noise[:, 2],
        )
    )
    measured = tc.fit_tle_correction(noisy, reference_tle=tle, epoch=fit.epoch)
    delta = np.array(
        [getattr(measured, k) - getattr(fit, k) for k in fit.covariance_order]
    )
    assert delta @ np.linalg.solve(measured.covariance, delta) < 20
    last_epoch = readings[-1]["time"]
    later_fit = tc.fit_tle_correction(noisy, reference_tle=tle, epoch=last_epoch)
    assert later_fit.to_tle() == measured.to_tle(at=last_epoch)
    assert later_fit.to_omm()["EPOCH"] == measured.to_omm(at=last_epoch)["EPOCH"]

    # Compare the local export against the established two-state UKF exporter.
    changing = replace(fit, epoch_offset_rate_s_s=0.02)
    after = readings[-1]["time"]
    local = tc.TleCorrection(
        tle,
        after,
        epoch_offset_s=fit.epoch_offset_s + 70 * 0.02,
        doppler_bias_hz=fit.doppler_bias_hz,
        covariance=np.eye(2),
    )
    assert changing.to_tle(at=after) == local.to_tle()
    assert changing.to_omm(at=after)["EPOCH"] == local.to_omm()["EPOCH"]
    assert changing.to_tle() != changing.to_tle(at=after)
    ukf = tc.EnsembleFilter.tle_epoch_ukf(
        noise=tc.TleProcessNoise(
            offset_psd_s2_s=0,
            bias_psd_hz2_s=0,
            max_offset_sigma_s=60,
            max_bias_sigma_hz=200,
        )
    )
    with pytest.raises(ValueError, match="two-state TLE UKF"):
        ukf.add_spacecraft(KEY, fit)

    partial = tc.TrackingData(KEY)
    partial.add_doppler(samples, batch.doppler_hz, sigma_hz=2.0)
    with pytest.raises(ValueError, match="simultaneous Doppler"):
        tc.fit_tle_correction(partial, reference_tle=tle, epoch=after)

    repeated = tc.TrackingData(KEY)
    repeated.add_joint(
        replace(batch, samples=replace(samples, epochs=[data["start"]] * len(readings)))
    )
    with pytest.raises(tc.RankDeficientError) as error:
        tc.fit_tle_correction(repeated, reference_tle=tle, epoch=after)
    assert (error.value.rank, error.value.parameters) == (2, 3)


@pytest.mark.parametrize("loss", ["l2", "huber", "cauchy"])
def test_soft_contact_weighted_bias_and_pointing_cost(contact_reference, loss):
    data, seed, expected_bias = contact_reference
    first = data.batches[0]
    # One new contact at a single epoch isolates its scalar bias from the orbit.
    # Its clean frequency and the three known contact biases come from the fixture.
    carrier_only = first.doppler_hz[0] - expected_bias[0]
    offsets = np.array([0.0, 1.0, 24.0, 0.0])
    sigma = np.array([1.0, 2.0, 1.0, 1.0])
    new_id = UUID(int=50)
    samples = replace(
        first.samples,
        contact_id=new_id,
        epochs=[first.samples.epochs[0]] * len(offsets),
    )
    data.add_joint(
        tc.ObservationBatch(
            samples=samples,
            covariance=(sigma**2)[:, None, None],
            doppler_hz=carrier_only + offsets,
        )
    )
    # Equal and opposite errors in two separate pointing observations give a
    # known quadratic cost of 9 at the true state, including under Cauchy.
    pointings = replace(first.samples, epochs=[first.samples.epochs[0]] * 2)
    data.add_joint(
        tc.ObservationBatch(
            samples=pointings,
            covariance=np.diag([1e-6, 1e-6]),
            azimuth_rad=first.azimuth_rad[0] + np.array([-0.003, 0.003]),
            elevation_rad=[first.elevation_rad[0]] * 2,
        )
    )

    def weights(r):
        if loss == "huber":
            return 1 / np.maximum(1, np.abs(r) / 2)
        if loss == "cauchy":
            return 1 / (1 + (r / 2) ** 2)
        return np.ones_like(r)

    # Bisection of the scalar score equation provides an independent reference.
    lo, hi = 0.0, 10.0
    for _ in range(70):
        mid = (lo + hi) / 2
        r = (mid - offsets) / sigma
        if (weights(r) * r / sigma).sum() < 0:
            lo = mid
        else:
            hi = mid
    bias = (lo + hi) / 2
    r = (bias - offsets) / sigma
    fit = tc.ODProblem(
        data,
        initial_guess=seed,
        force_model=FORCES,
        profile=tc.ContactBiasFit(loss=loss, f_scale=2),
    ).solve()
    assert fit.contact_bias_hz[new_id] == pytest.approx(bias, abs=0.002)
    np.testing.assert_allclose(fit.estimate.position_m, seed.position_m, atol=2, rtol=0)
    assert fit.whitened_rss == pytest.approx(r @ r + 18, abs=0.002)
    if loss == "l2":
        assert fit.estimate.covariance.shape == (6, 6)
        return
    np.testing.assert_allclose(fit.doppler_weights[-len(r) :], weights(r), atol=1e-5)
    rho = (
        np.where(abs(r) <= 2, 0.5 * r * r, 2 * (abs(r) - 1))
        if loss == "huber"
        else 2 * np.log1p((r / 2) ** 2)
    )
    assert fit.objective_cost == pytest.approx(rho.sum() + 9, abs=0.001)
    assert fit.estimate.covariance is None
    assert fit.covariance_method is None


def test_robust_contact_reports_rank_and_iteration_failures(contact_reference):
    full, seed, _ = contact_reference
    with pytest.raises(tc.FitError, match="(?i)iter"):
        tc.ODProblem(
            full,
            initial_guess=seed,
            force_model=FORCES,
            profile=tc.ContactBiasFit(loss="huber", max_iterations=0),
        ).solve()
    b = full.batches[0]
    single = tc.TrackingData(KEY)
    single.add_joint(
        tc.ObservationBatch(
            samples=replace(b.samples, epochs=b.samples.epochs[:1]),
            covariance=np.array([[1.0]]),
            doppler_hz=b.doppler_hz[:1],
        )
    )
    with pytest.raises(RuntimeError, match="(?i)singular"):
        tc.ODProblem(
            single,
            initial_guess=seed,
            force_model=FORCES,
            profile=tc.ContactBiasFit(loss="cauchy"),
        ).solve()


def test_huber_contact_full_prior_cost_and_recovery(contact_reference):
    data, seed, _ = contact_reference
    b = data.batches[0]
    single = tc.JobData(KEY)
    single.add_joint(
        tc.ObservationBatch(
            samples=replace(b.samples, epochs=b.samples.epochs[:1]),
            doppler_hz=b.doppler_hz[:1],
            covariance=np.eye(1),
        )
    )
    seed = replace(seed, drag_m2_kg=None)
    covariance = np.diag([4.0, 9.0, 16.0, 0.01, 0.02, 0.04])
    covariance[1, 3] = covariance[3, 1] = 0.24
    offset = np.array([4.0, -12.0, 7.0, 0.1, -0.15, 0.08])
    prior = replace(
        seed,
        position_m=seed.position_m + offset[:3],
        velocity_m_s=seed.velocity_m_s + offset[3:],
        covariance=covariance,
    )
    problem = tc.ODProblem(
        single,
        initial_guess=seed,
        weighted_prior=prior,
        force_model=FORCES,
        profile=tc.ContactBiasFit(loss="huber"),
    )
    # One freely fitted contact offset absorbs the single Doppler residual.
    initial = replace(
        problem, profile=replace(problem.profile, gradient_tolerance=1e20)
    ).solve()
    assert initial.objective_cost == pytest.approx(
        0.5 * offset @ np.linalg.solve(covariance, offset)
    )
    fit = problem.solve()
    assert fit.used_weighted_prior and fit.estimate.covariance is None
    np.testing.assert_allclose(
        fit.estimate.position_m, prior.position_m, atol=0.001, rtol=0
    )
    np.testing.assert_allclose(
        fit.estimate.velocity_m_s, prior.velocity_m_s, atol=1e-5, rtol=0
    )
    assert fit.doppler_weights.shape == (1,)
    assert fit.last_contributing_epoch == b.samples.epochs[0]


def test_huber_weak_prior_agrees_with_unweighted(contact_reference):
    data, seed, _ = contact_reference
    seed = replace(seed, drag_m2_kg=None)
    problem = tc.ODProblem(
        data,
        initial_guess=seed,
        force_model=FORCES,
        profile=tc.ContactBiasFit(loss="huber"),
    )
    nominal = problem.solve()
    prior = replace(seed, covariance=np.eye(6) * 1e18)
    weak = replace(problem, weighted_prior=prior).solve()
    assert weak.used_weighted_prior and not nominal.used_weighted_prior
    np.testing.assert_allclose(
        weak.estimate.position_m, nominal.estimate.position_m, atol=0.01, rtol=0
    )
    np.testing.assert_allclose(
        weak.estimate.velocity_m_s, nominal.estimate.velocity_m_s, atol=1e-4, rtol=0
    )
