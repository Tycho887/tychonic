"""Verify the paired FOREST deliveries against their OEMs and render the results."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import tychonic as tc

from . import forest_delivery as fd
from .forest_minimax import ROOT, SOLVERS, Window
from .forest_pilot import sha256
from .forest_study import HOLDOUT, TRAIN, write_rows

NAMES = {"contact_bias": "Doppler only", "constrained": "Doppler + pointing cones"}
DAYS = (*TRAIN, HOLDOUT)


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def score(row):
    return f"{float(row['rmse_km']):.2f}" if row.get("rmse_km") else row["status"]


def verify_scores(out, rows):
    """Re-read and score every selected OEM, preserving partial GNSS coverage."""
    minutes = []
    for day in DAYS:
        window = Window.load(day)
        products = [r for r in rows if int(r["spacecraft"]) == day]
        assert {r["solver"] for r in products} == set(SOLVERS) and len(products) == 2
        for row in products:
            assert row["selection_sha256"] == window.stamps["rates"]
            if not row.get("oem"):
                assert not row.get("rmse_km")
                continue
            assert sha256(out / row["oem"]) == row["oem_sha256"]
            assert int(row["biases"]) == int(row["passes"])
            if row["solver"] == "constrained":
                assert int(row["cones"]) > 0
                assert 0 <= float(row["max_pointing_violation_rad"]) <= 1e-8
            arc = tc.EstimateArc.from_oem(out / row["oem"])
            t0 = datetime.fromisoformat(row["delivery_epoch"])
            samples = fd.compare_oem(
                f"FOREST-{day}-{row['solver']}", arc, window.ref, fd.next_hour(t0)
            )
            metrics = fd.position_metrics([s["error_km"] for s in samples])
            assert sum(s["reference_qualified"] for s in samples) == int(
                row["reference_minutes"]
            )
            for key, value in metrics.items():
                np.testing.assert_allclose(
                    value, float(row[key]), rtol=1e-11, atol=1e-9
                )
            minutes.extend(samples)
    write_rows(out / "minutes.csv", minutes)


def verify_controls(controls):
    previous = records(Path("artifacts/forest-delivery/products.csv"))
    for row in controls:
        if row["solver"] != "contact_bias":
            continue
        mode = {"l2": "baseline", "frozen_huber": "tuned"}[row["profile"]]
        n = row["spacecraft"]
        (old,) = [
            r for r in previous if r["product_id"] == f"FOREST-{n}-12h-doppler-{mode}"
        ]
        assert (row["selection_sha256"], row["delivery_epoch"]) == (
            old["selection_sha256"],
            old["delivery_epoch"],
        )
        if old["rmse_km"]:
            np.testing.assert_allclose(
                float(row["rmse_km"]), float(old["rmse_km"]), atol=1e-6, rtol=0
            )
        else:
            assert not row.get("rmse_km") and row["status"] == "solver_failure"


def accuracy_table(rows):
    return [
        "| Solver | FOREST-16 | FOREST-17 | FOREST-18 | FOREST-19 "
        "(reserved) | ≤10 km |",
        "|---|---:|---:|---:|---:|---:|",
        *[accuracy_line(s, rows) for s in SOLVERS],
    ]


def accuracy_line(solver, rows):
    subset = sorted(
        (r for r in rows if r["solver"] == solver), key=lambda r: int(r["spacecraft"])
    )
    hits = sum(float(r["rmse_km"]) <= 10 for r in subset if r.get("rmse_km"))
    return "| " + " | ".join([NAMES[solver], *map(score, subset), f"{hits}/4"]) + " |"


def control_table(rows):
    lines = [
        "| Control | FOREST-16 | FOREST-17 | FOREST-18 | FOREST-19 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, k in (
        ("contact_bias", "l2"),
        ("contact_bias", "frozen_huber"),
        ("constrained", "l2"),
    ):
        subset = sorted(
            (r for r in rows if r["solver"] == s and r["profile"] == k),
            key=lambda r: int(r["spacecraft"]),
        )
        lines.append(
            "| " + " | ".join([f"{NAMES[s]}, {k}", *map(score, subset)]) + " |"
        )
    return lines


def fit_details(rows):
    lines = [
        "| Solver | FOREST | Status | Peak error (km) | GNSS minutes "
        "| Biases / passes | Cones | Max excess (rad) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda r: (r["solver"], int(r["spacecraft"]))):
        peak = f"{float(r['peak_km']):.2f}" if r.get("peak_km") else "—"
        values = [
            NAMES[r["solver"]],
            r["spacecraft"],
            r["status"],
            peak,
            r["reference_minutes"],
            f"{r.get('biases') or '—'} / {r['passes']}",
            r.get("cones") or "—",
            r.get("max_pointing_violation_rad") or "—",
        ]
        lines.append("| " + " | ".join(values) + " |")
    return lines


def profile_summary(selected):
    lines = []
    for s, entry in selected.items():
        p = entry["settings"]
        settings = (
            f"{p['loss']} loss, {p['strong_hz']:.3f} Hz at Eb/N0 ≥10 dB, "
            f"{p['weak_hz']:.3f} Hz below 10 dB, loss scale {p['f_scale']:.5f}σ"
        )
        if s == "constrained":
            settings += f", {p['pointings']} pointing(s) per pass, 5° full diameter"
        lines.append(
            f"- **{NAMES[s]}** used {settings}. "
            f"{entry['complete_profiles']}/49 settings delivered every training day."
        )
    return lines


def misses(rows):
    lines = []
    for row in rows:
        if not row.get("rmse_km"):
            detail = row.get("reason") or row["status"]
        elif float(row["rmse_km"]) > 10:
            detail = f"{float(row['rmse_km']) - 10:.2f} km above target"
        else:
            continue
        lines.append(f"- {NAMES[row['solver']]}, FOREST-{row['spacecraft']}: {detail}.")
    return lines


def time_diagnostics(out):
    lines = []
    budgets = {
        "constrained-time-diagnostic.csv": "600 s and 900 MiB",
        "extended-candidate.csv": "900 s and 1,800 MiB",
    }
    for name, budget in budgets.items():
        if not (out / name).exists():
            continue
        lines.extend(["", f"Worker budget of {budget}. [Fit records]({name})", ""])
        for row in records(out / name):
            outcome = row.get("reason") or f"{score(row)} km RMSE"
            lines.append(
                f"- FOREST-{row['spacecraft']}, {row['profile']}, "
                f"{float(row['runtime_s']):.0f} s. {outcome}."
            )
    return lines


def main(out):
    frozen = json.loads((out / "frozen.json").read_text())
    evaluation = json.loads((out / "evaluation.json").read_text())
    assert sha256(out / "frozen.json") == evaluation["freeze_sha256"]
    assert sha256(out / "trials.csv") == frozen["trials_sha256"]
    products = records(out / "products.csv")
    train = records(out / "trials.csv")
    assert len(train) == 2 * 49 * 3
    assert set(int(r["spacecraft"]) for r in train) == set(TRAIN)
    controls = records(out / "training-controls.csv")
    controls.extend(
        r
        for r in records(out / "holdout.csv")
        if r["profile"] in ("l2", "frozen_huber")
        and (r["solver"] == "contact_bias" or r["profile"] == "l2")
    )
    verify_controls(controls)
    verify_scores(out, products)
    lines = [
        "# FOREST next-hour burst-radio replay",
        "",
        "The engineering target is a delivered next-hour 3D position "
        "RMSE ≤10 km on each of four spacecraft-days. Errors are in "
        "kilometres.",
        "",
        *accuracy_table(products),
        "",
        *misses(products),
        "",
        "## Controls",
        "",
        *control_table(controls),
        "",
        "The Doppler-only L2 and frozen Huber controls reproduce the "
        "previous delivery replay, including the failed FOREST-19 L2 "
        "fit.",
        "",
        "## Frozen settings and candidate outcomes",
        "",
        *profile_summary(frozen["selected"]),
        "",
    ]
    for s in SOLVERS:
        counts = Counter(r["status"] for r in train if r["solver"] == s)
        lines.append(
            f"- {NAMES[s]} training attempts: "
            + ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
            + "."
        )
    lines.extend(
        [
            "",
            "Each solver used the same 12-hour Doppler rows, TLE and "
            "one fitted frequency bias per pass. The Doppler-only fit "
            "used fixed zero drag. The constrained fit estimated "
            "nonnegative drag and enforced the selected encoder "
            "bounds. The 5° full cone is the pilot antenna "
            "assumption. Forecasts carry forward the fitted drag.",
            "",
            "## Appendix A scoring and MS1-C",
            "",
            *fit_details(products),
            "",
        ]
    )
    for r in records(out / "benchmarks.csv"):
        lines.append(
            f"- Doppler-only {r['reference_policy']}, {r['eligible']} scored. "
            f"p50 {float(r['p50_km']):.2f} km "
            f"and p95 {float(r['p95_km']):.2f} km ({r['status']})."
        )
    lines.extend(
        [
            "",
            "Each RMSE uses 60 GCRF position errors, one per minute "
            "following the last contributing observation, scored "
            "against the independent smoothed GNSS OEM. FOREST-16 and "
            "-19 have partial GNSS support and their prior first "
            "appears in the first contributing contact. Their "
            "complete-OEM errors are exploratory. Formal MS1-C "
            "applies to Doppler-only products and requires p50 ≤10 km "
            "and p95 ≤20 km. The qualified cohort contains FOREST-17 "
            "and -18, both training days.",
            "",
            "## Reproduction",
            "",
            "The seeded design covers 48 robust settings per solver, "
            "including the previous frozen Huber weights, and a "
            "constant 750 Hz L2 control. Select the setting with the "
            "most delivered training days, then the lowest worst-day "
            "RMSE, then the lowest mean. Both configurations were "
            "frozen before running any new FOREST-19 fit. The "
            "previous campaign scores were already known. Trials used "
            "a 75 s and 900 MiB worker budget.",
            "",
            "From the campaign checkout with Satkit data provisioned, run",
            "",
            "```sh",
            'export SATKIT_DATA="$HOME/.local/share/satkit-data" SATKIT_OFFLINE=1',
            "export POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
            "out=artifacts/forest-minimax-repeat",
            '.venv/bin/python -m scripts.forest_minimax --workers 7 --output "$out"',
            '.venv/bin/python -m scripts.forest_minimax_report --output "$out"',
            "```",
            "",
            "[Per-product results and OEM paths](products.csv) · "
            "[Selected forecast minutes](minutes.csv) · [Training "
            "trials](trials.csv) · [Frozen settings and "
            "hashes](frozen.json) · [Holdout results](holdout.csv) · "
            "[MS1-C results](benchmarks.csv)",
        ]
    )
    diagnostics = time_diagnostics(out)
    if diagnostics:
        lines.extend(["", "## Longer constrained training runs", "", *diagnostics])
    angles = out / "training-pointing-check.csv"
    if angles.exists():
        considered = [
            r
            for r in records(angles)
            if r["spacecraft"] == "16" and r["requested"] == "3"
        ]
        errors = [
            float(r["pointing_error_deg"])
            for r in considered
            if r["reference_supported"] == "True"
        ]
        lines.extend(
            [
                "",
                f"On FOREST-16, GNSS supported {len(errors)}/{len(considered)} "
                f"of the reconstructed three-per-pass pointing epochs. The largest "
                f"supported boresight error was {max(errors):.2f}° for a 2.5° "
                "half cone. [Training pointing check](training-pointing-check.csv)",
            ]
        )
    if (out / "resume.json").exists():
        lines.extend(
            [
                "",
                "The replay retained 293 verified training records after one native "
                "IRLS line-search failure interrupted result aggregation. Rechecking "
                "that fit recorded its solver failure before the profiles were frozen. "
                "[Recovery manifest](resume.json) · [Original driver](driver.py)",
            ]
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
