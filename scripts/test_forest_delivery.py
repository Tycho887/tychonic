"""Regression cases for the Appendix A sampling, aggregation and tier decision."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("polars")
pytest.importorskip("optuna")
from scripts import forest_delivery as fd  # noqa: E402


def test_score_uses_si_oem_3d_errors_at_exact_delivery_offsets():
    t0 = datetime(2026, 5, 3, 20, 10, 33, 123456, UTC)
    epochs = fd.next_hour(t0)
    assert epochs == [t0 + timedelta(minutes=i) for i in range(1, 61)]
    labels = list(map(fd.utc, [t0, *epochs]))
    reference = np.tile([7e6, 0, 0, 0, 7500, 0], (61, 1))
    forecast = reference.copy()
    forecast[0, 1] += 1e6  # Delivery itself is outside the scoring window.
    forecast[-1, :2] += [3000, 4000]
    arc = fd.tc.EstimateArc(labels, forecast)
    ref = fd.Reference(
        fd.tc.EstimateArc(labels, reference), [t0, *epochs], [(60, True)]
    )
    samples = fd.compare_oem("example", arc, ref, epochs)
    assert all(s["reference_qualified"] for s in samples)
    assert fd.position_metrics([s["error_km"] for s in samples]) == pytest.approx(
        {"rmse_km": 5 / np.sqrt(60), "peak_km": 5, "horizon_km": 5}
    )
    with pytest.raises(ValueError, match="60 finite"):
        fd.position_metrics([0.0] * 59)


def test_reference_gap_requires_the_actual_bracketing_fix_class():
    start = datetime(2026, 5, 3, tzinfo=UTC)
    end = start + timedelta(minutes=7)
    ref = fd.Reference(None, [start, end], [(150, True), (720, False), (1500, True)])
    assert ref.support(start) == (True, 0)
    assert ref.support(start + timedelta(minutes=1)) == (False, 420)
    assert ref.support(end + timedelta(seconds=1)) == (False, None)


def test_tier_decision_uses_one_nearest_rank_per_product_and_both_limits():
    base = dict(
        tier="MS1-C",
        profile="tuned",
        prior_seen_before_pass=True,
        prior_seen_before_lock=True,
        passes=3,
        status="qualified",
    )
    rows = [dict(base, rmse_km=score) for score in (10, 20)]
    rows += [
        dict(base, rmse_km=80, status="reference_unsupported"),
        dict(base, status="fit_failed"),
        dict(base, rmse_km=90, passes=2),
        dict(base, rmse_km=95, prior_seen_before_pass=False),
        dict(base, rmse_km=99, tier=None),
    ]
    strict = fd.benchmark(rows, "MS1-C", "tuned", "qualified_gnss")
    assert (strict["attempted"], strict["eligible"]) == (6, 2)
    assert [strict[k] for k in ("p50_km", "p90_km", "p95_km")] == [10, 20, 20]
    assert strict["status"] == "met"
    exploratory = fd.benchmark(rows, "MS1-C", "tuned", "complete_oem")
    assert exploratory["status"] == "exceeds_limits_exploratory"
    assert exploratory["eligible"] == 4
    assert fd.benchmark(rows, "MS1-E", "tuned", "qualified_gnss")["p50_km"] is None
    for scores in [(10.01, 19), (1, 20.01)]:
        misses = [dict(base, rmse_km=score) for score in scores]
        assert (
            fd.benchmark(misses, "MS1-C", "tuned", "qualified_gnss")["status"]
            == "missed"
        )
    assert fd.burst_tier(12, 23.99) == "MS1-C"
    assert fd.burst_tier(12, 24) is None
    assert fd.burst_tier(24, 48) is None
    assert fd.burst_tier(24, 48.01) == "MS1-E"
