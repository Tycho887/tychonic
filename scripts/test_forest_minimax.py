"""Regression cases for the paired design and worst-day selection."""

import pytest

pytest.importorskip("polars")
pytest.importorskip("optuna")
from scripts import forest_minimax as study  # noqa: E402


def test_paired_design_includes_frozen_start_and_balanced_pointing_budgets():
    start = dict(loss="huber", strong_hz=200, weak_hz=6000, f_scale=2)
    soft = study.candidates("contact_bias", start)
    hard = study.candidates("constrained", start)
    assert len(soft) == 49  # One L2 control and 48 robust profiles.
    assert soft.keys() == hard.keys()
    assert hard["frozen_huber"] == study.Settings(**start, pointings=3)
    for key in soft:
        left, right = soft[key], hard[key]
        assert left.pointings == 0
        assert (left.loss, left.strong_hz, left.weak_hz, left.f_scale) == (
            right.loss,
            right.strong_hz,
            right.weak_hz,
            right.f_scale,
        )
    robust = [p for key, p in hard.items() if key != "l2"]
    for loss in ("huber", "cauchy"):
        for cones in (1, 3, 5):
            assert sum(p.loss == loss and p.pointings == cones for p in robust) == 8


def test_selection_prioritizes_delivery_worst_day_then_mean():
    def rows(scores):
        return [dict(rmse_km=x) if x is not None else {} for x in scores]

    assert study.rank(rows([12, 12, 12])) < study.rank(rows([1, 1, None]))
    assert study.rank(rows([8, 8, 8])) < study.rank(rows([1, 1, 9]))
    assert study.rank(rows([5, 5, 8])) < study.rank(rows([8, 8, 8]))


def test_native_numerical_failure_is_an_unscored_trial(monkeypatch):
    from unittest.mock import Mock

    from tychonic import _native

    sender = Mock()
    error = _native.NumericalError("IRLS line search could not reduce the objective")
    monkeypatch.setattr(study, "solve", Mock(side_effect=error))
    study.worker(sender, ())
    sender.send.assert_called_once_with(
        (True, dict(status="solver_failure", reason=str(error)))
    )
