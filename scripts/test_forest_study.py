"""Checks on the development/holdout boundary and replay identity."""

import csv
from types import SimpleNamespace

import pytest

pytest.importorskip("optuna")
pytest.importorskip("polars")
from scripts import forest_study as fs  # noqa: E402


def test_study_scores_equal_days_and_retains_failed_cases(tmp_path, monkeypatch):
    days = [SimpleNamespace(number=n, stamps={"spacecraft": n}) for n in fs.TRAIN]
    seen = []

    def evaluate(day, profile, receipts):
        seen.append(day.number)
        if len(seen) == 2:
            return dict(spacecraft=day.number, status="compute_limit", error="timeout")
        return dict(spacecraft=day.number, status="converged", position_m=day.number)

    monkeypatch.setattr(fs, "evaluate", evaluate)
    monkeypatch.setattr(fs, "TRIALS", 2)
    record = fs.train(days, None, tmp_path, {})
    assert seen == [16, 17, 18] * 2
    assert record["trial"] == 1
    assert record["qualified"] == 1
    assert record["mean_m"] == 17.0
    with (tmp_path / "trials.csv").open() as source:
        trials = list(csv.DictReader(source))
    assert len(trials) == 6
    assert trials[1]["status"] == "compute_limit"
    assert all(row["mean_m"] == "" for row in trials[:3])
    with pytest.raises(ValueError, match="training requires exactly"):
        fs.train([*days[:-1], SimpleNamespace(number=19)], None, tmp_path, {})


def test_receipts_require_same_profile_data_and_software(tmp_path):
    receipts = fs.Receipts(tmp_path, {"binary": "build-a"})
    request = [{"rf": "rf-hash", "oem": "oem-hash"}, {"f_scale": 1}, "selection"]
    key = receipts.key(request)
    receipts.save(key, {"status": "converged"})
    assert receipts.get(key)["status"] == "converged"
    assert receipts.get(receipts.key([request[0], {"f_scale": 2}, request[2]])) is None
    assert receipts.get(receipts.key([{"rf": "another"}, *request[1:]])) is None
    assert (
        receipts.get(fs.Receipts(tmp_path, {"binary": "build-b"}).key(request)) is None
    )
