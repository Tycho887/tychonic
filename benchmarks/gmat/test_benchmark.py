"""Offline preflight and scoring regressions. Run from the repository root."""

import copy
import gzip
import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import tychonic as tc

from .__main__ import REPORT, RESULTS
from .reference import (
    CARRIER,
    CASES,
    FOV,
    LIGHT_SPEED,
    SIGMAS,
    load,
    score_minutes,
    topocentric,
)
from .report import NAMES, archive_groups, fmt, render, verify_replayed_objectives
from .study import Case, attempt, direction, near_three, scores


def test_equatorial_station_angles_and_one_way_frequency():
    # At zero latitude and longitude the local E, N, U axes are +Y, +Z, +X.
    state = [[6378137, 0, 1000, 0, 0, 3], [6379137, 1000, 0, 1, 1, 0]]
    slant, model = topocentric(np.array(state), ["site", 0, 0, 0])
    np.testing.assert_allclose(slant, [1000, 1000 * np.sqrt(2)])
    np.testing.assert_allclose(
        model[:, 0], -CARRIER / LIGHT_SPEED * np.array([3, np.sqrt(2)])
    )
    np.testing.assert_allclose(model[:, 1:], [[0, 0], [np.pi / 2, np.pi / 4]])


@pytest.mark.parametrize("name", CASES)
def test_frozen_schedule_and_paired_inputs(name):
    case = Case(name)
    rows = case.rows
    assert np.all(rows[:, 5] > np.deg2rad(10))
    assert all(len(g) >= 3 for g in case.groups)
    assert rows[:, 0].max() <= CASES[name]["hours"] * 60
    np.testing.assert_array_equal(
        score_minutes(int(max(rows[:, 0]))), case.fixture["minutes"]
    )
    data, seed = case.measurements(7)
    repeated, repeated_seed = Case(name).measurements(7)
    np.testing.assert_array_equal(repeated, data)
    assert seed == repeated_seed
    assert not np.array_equal(case.measurements(8)[0], data)
    np.testing.assert_array_equal(case.measurements(0)[0], rows[:, 3:])
    joint, rates = case.tracking(data, True), case.tracking(data, False)
    for a, b in zip(joint.batches, rates.batches, strict=True):
        assert a.samples == b.samples
        np.testing.assert_array_equal(a.doppler_hz, b.doppler_hz)
        assert a.covariance[0, 0] == b.covariance[0, 0] == SIGMAS[0] ** 2
    assert datetime.fromisoformat(max(case.times)) == datetime.fromisoformat(
        case.forecast_epochs[0]
    )


def test_projection_and_cone_geometry():
    # Independent constant offsets disappear within each contact.
    case = Case("leo")
    offsets = np.arange(len(case.groups)) - 3.5
    projected = case.project(offsets[case.contacts] + case.rows[:, 3])
    np.testing.assert_allclose(projected, case.project(case.rows[:, 3]), atol=1e-10)
    for group in case.groups:
        assert abs(projected[group].mean()) < 1e-10
    pair = direction(np.deg2rad([[359.99, 0], [0.01, 0]]))
    angle = np.arctan2(np.linalg.norm(np.cross(*pair)), pair[0] @ pair[1])
    assert 0 < angle < FOV / 2
    np.testing.assert_array_equal(near_three(np.arange(5), [9, 4, 0, 4, 9]), [2, 1, 3])
    np.testing.assert_array_equal(near_three(np.arange(5), [0, 4, 5, 6, 9]), [0, 1, 2])


def test_scores_exclude_delivery_and_use_reference_rtn():
    truth = np.tile([7e6, 0, 0, 0, 7500, 0], (62, 1)).astype(float)
    estimate = truth.copy()
    estimate[0, 0] += 1e5
    estimate[1:61, 1] += 12
    estimate[-1, 2] -= 7
    estimate[-1, 3] += 2
    values = scores(estimate, truth, truth)
    assert values["hour_rmse_m"] == 12
    last = values["endpoints"]["24h"]
    assert last["rtn_m"] == [0, 0, -7]
    assert last["vel_m_s"] == 2
    assert fmt(100) == "100"


def test_solver_failure_produces_no_score():
    def fail(*args):
        raise tc.FitError("maximum iterations exceeded")

    record, arc = attempt(SimpleNamespace(fit=fail), "calibrated", None)
    assert record["status"] == "failed" and arc is None
    assert "endpoints" not in record


def test_incomplete_or_unpaired_records_are_rejected():
    fits = {m: {"status": "failed"} for m in NAMES}
    record = {"case": "meo", "trial": 0, "fits": fits, "pairs": {}}
    sample = dict(cases=["meo"], trials=0, records=[record])
    assert archive_groups(sample)["meo"][0] == record
    bad = copy.deepcopy(sample)
    bad["records"][0]["pairs"]["public"] = {}
    with pytest.raises(ValueError, match="denominator"):
        archive_groups(bad)
    with pytest.raises(ValueError, match="incomplete"):
        archive_groups(dict(sample, trials=1))
    with pytest.raises(ValueError, match="duplicate"):
        archive_groups(dict(sample, records=[record] * 2))


def test_replayed_objective_detects_a_unit_or_bias_error():
    fit = dict(status="ok", rss=36.0, projected_rss=1.0)
    record = dict(case="meo", trial=2, fits=dict(projected_lm=fit))
    with pytest.raises(ValueError, match="RSS replay differs"):
        verify_replayed_objectives(
            dict(environment=dict(schedules={"meo": {"rows": 9}}), records=[record])
        )


def test_historical_archive_keeps_its_force_assumptions():
    archive = RESULTS.with_name("results-before-regimes.json.gz")
    report = render(json.loads(gzip.decompress(archive.read_bytes())))
    assert "seven parameters in all constrained solves" in report
    assert archive.name in report


def test_published_archive_reproduces_report_and_objectives():
    payload = json.loads(gzip.decompress(RESULTS.read_bytes()))
    assert REPORT.read_text() == render(payload)
    assert payload["cases"] == list(CASES) and payload["trials"] == 3
    groups = archive_groups(payload)
    for name, cohort in groups.items():
        n = len(load(name)["observations"])
        fit_drag = name == "leo"
        assert cohort[0]["baseline"]["orbit_columns"] == (7 if fit_drag else 6)
        assert payload["force_models"][name]["regime"] == name
        for record in cohort.values():
            for fit in record["fits"].values():
                if fit["status"] == "ok":
                    if fit_drag:
                        assert fit["drag"] > 1e-6
                    else:
                        assert fit["drag"] is None
            for method in ("projected_lm", "projected_constrained"):
                fit = record["fits"][method]
                if fit["status"] == "ok":
                    # Independent repropagation should reproduce the objective
                    # to 0.001 measurement sigma in per-row whitened RMS.
                    assert (
                        abs(np.sqrt(fit["rss"] / n) - np.sqrt(fit["projected_rss"] / n))
                        < 0.001
                    )


@pytest.mark.parametrize(
    ("name", "method"),
    [
        ("leo", "constrained"),
        ("meo", "calibrated"),
        ("geo", "calibrated"),
        ("cislunar", "calibrated"),
    ],
)
def test_independent_noiseless_refit(name, method):
    from .replay import execute

    payload = json.loads(gzip.decompress(RESULTS.read_bytes()))
    ref = archive_groups(payload)[name][0]["fits"][method]
    fresh = execute(name, 0, method, "ordinary")["result"]
    assert fresh["status"] == ref["status"] == "ok"
    state = np.array(fresh["initial_epoch_state"]) - ref["initial_epoch_state"]
    # A metre at the initial epoch and at +24 h is sufficient to detect a
    # different numerical solution on these frozen, noiseless reference cases.
    assert np.linalg.norm(state[:3]) < 1
    assert np.linalg.norm(state[3:]) < 0.001
    difference = fresh["endpoints"]["24h"]["pos_m"] - ref["endpoints"]["24h"]["pos_m"]
    assert abs(difference) < 1
