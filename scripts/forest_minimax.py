"""Tune two FOREST burst-radio batch solvers for worst next-hour position RMSE."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from uuid import UUID

import numpy as np
import polars as pl
import tychonic as tc
from tychonic import _native

from . import forest_delivery as fd
from .forest_pilot import AZ, EL, UNCERTAINTY, identifier, load_day, sha256
from .forest_study import (
    HOLDOUT,
    LIMITS,
    SEED,
    TRAIN,
    TRIALS,
    CaseLimit,
    Profile,
    Receipts,
    bounded_fit,
    implementation_manifest,
    write_json,
    write_rows,
)

CONE_DEG = 5.0
ROOT = Path("artifacts/forest-minimax")
SOLVERS = ("contact_bias", "constrained")


@dataclass(frozen=True)
class Settings(Profile):
    pointings: int = 0

    @property
    def solver(self):
        return "constrained" if self.pointings else "contact_bias"


def candidates(solver, frozen):
    """Stratify the continuous log ranges and balance loss and pointing budgets."""
    rng = np.random.default_rng(SEED)
    count = TRIALS - 1
    samples = []
    for lo, hi in ((150, 1500), (3000, 50000), (0.75, 4)):
        u = (rng.permutation(count) + rng.random(count)) / count
        samples.append(lo * (hi / lo) ** u)
    # Include the frozen Huber/three-cone start in the balanced 48-run design.
    factors = [(loss, k) for loss in ("huber", "cauchy") for k in (1, 3, 5)] * 8
    factors.remove(("huber", 3))
    rng.shuffle(factors)
    hard = solver == "constrained"
    settings = {
        "l2": Settings(pointings=3 if hard else 0),
        "frozen_huber": Settings(**frozen, pointings=3 if hard else 0),
    }
    for i, ((loss, k), values) in enumerate(
        zip(factors, zip(*samples), strict=True), 1
    ):
        settings[f"trial_{i:02d}"] = Settings(
            loss, *map(float, values), k if hard else 0
        )
    return settings


@dataclass
class Window:
    number: int
    start: str
    tle: tuple
    rates: pl.DataFrame
    angles: pl.DataFrame
    ref: fd.Reference
    metadata: dict
    stamps: dict

    @classmethod
    def load(cls, number):
        root, pilot = Path("validation"), Path("artifacts/forest-results")
        day = load_day(root, pilot, number)
        raw = pl.read_parquet(root / f"forest{number}.parquet")
        prior = fd.AssignedPrior.from_telemetry(raw, day.tle)
        start = datetime.fromisoformat(day.start)
        end = start + timedelta(hours=12)
        rates = fd.doppler_rows(raw).filter(pl.col("timestamp").is_between(start, end))
        # Missing encoder data must never remove an otherwise valid Doppler row.
        angles = day.data.join(rates.select("obs_id"), on="obs_id", how="semi").sort(
            "timestamp", "contact_id", "antenna"
        )
        first, t0 = rates["timestamp"].min(), rates["timestamp"].max()
        first_pass = min(prior.contact_starts[c] for c in rates["contact_id"].unique())
        age = (first - prior.epoch).total_seconds() / 3600
        directory = pilot / f"forest{number}"
        reference = fd.Reference.load(directory, number)
        n_ref = sum(reference.support(t)[0] for t in fd.next_hour(t0))
        metadata = dict(
            spacecraft=number,
            window_h=12,
            window_start=day.start,
            window_end=fd.utc(end),
            delivery_epoch=fd.utc(t0),
            rows=len(rates),
            passes=rates["contact_id"].n_unique(),
            reference_minutes=n_ref,
            prior_age_h=age,
            prior_seen_before_pass=prior.first_seen < first_pass,
            prior_seen_before_lock=prior.first_seen < first,
            selection_sha256=identifier(rates),
        )
        stamps = dict(
            **day.stamps,
            rates=identifier(rates),
            angles=identifier(angles),
            reference_manifest=sha256(directory / "manifest.json"),
        )
        return cls(
            number, day.start, day.tle, rates, angles, reference, metadata, stamps
        )


def add_pointings(job, angles, budget):
    count = 0
    for group in angles.partition_by(["contact_id", "antenna"], maintain_order=True):
        row = group.row(0, named=True)
        samples = tc.ContactSamples(
            UUID(row["contact_id"]),
            tc.GroundStation(
                row["antenna"],
                row["station_lat"],
                row["station_lon"],
                row["station_alt"],
            ),
            list(map(fd.utc, group["timestamp"])),
            observation_ids=group["obs_id"].to_list(),
        )
        job.add_joint(
            tc.ObservationBatch(
                samples=samples,
                azimuth_rad=np.deg2rad(group[AZ].to_numpy()),
                elevation_rad=np.deg2rad(group[EL].to_numpy()),
                covariance=np.eye(2),
            )
        )
    # The native selector retains min(budget, distinct epochs) within each contact.
    for group in angles.partition_by("contact_id"):
        count += min(budget, group["timestamp"].n_unique())
    if count == 0:
        raise ValueError("constrained replay needs at least one pointing")
    return count


def solve(rates, angles, start, tle, settings, path, number):
    job = fd.doppler_tracking(rates, settings)
    options = dict(loss=settings.loss, f_scale=settings.f_scale)
    cones = 0
    if settings.pointings:
        cones = add_pointings(job, angles, settings.pointings)
        solver = tc.ConstrainedFit(
            **options,
            full_fov_rad=np.deg2rad(CONE_DEG),
            pointings_per_contact=settings.pointings,
        )
    else:
        solver = tc.ContactBiasFit(**options)
    model = tc.ForceModel()
    problem = tc.ODProblem(
        job,
        initial_guess=tc.StateEstimate.from_tle(tle, at=start, uncertainty=UNCERTAINTY),
        force_model=model,
        profile=solver,
    )
    t0 = rates["timestamp"].max()
    fit = problem.solve(output_epoch=fd.utc(t0))
    if datetime.fromisoformat(fit.last_contributing_epoch) != t0:
        raise ValueError("delivery differs from the last contributing measurement")
    biases = {str(k): float(v) for k, v in fit.contact_bias_hz.items()}
    if biases.keys() != set(rates["contact_id"]) or not all(
        map(math.isfinite, biases.values())
    ):
        raise ValueError("expected one finite fitted bias per contributing pass")
    violation = fit.max_pointing_violation_rad
    drag = fit.estimate.drag_m2_kg
    if cones and (
        violation is None
        or not 0 <= violation <= 1e-8
        or drag is None
        or not 0 <= drag < math.inf
    ):
        raise ValueError("invalid returned pointing violation or fitted drag")
    arc = fit.estimate.to_arc(
        list(map(fd.utc, [t0, *fd.next_hour(t0)])), force_model=model
    )
    temp = path.with_suffix(".part")
    arc.write_oem(
        temp,
        object_name=f"FOREST-{number}",
        object_id=rates["spacecraft_id"][0],
        originator="Tychonic",
    )
    temp.replace(path)
    return dict(
        oem=path.name,
        biases=len(biases),
        contact_bias_hz=biases,
        cones=cones,
        max_pointing_violation_rad=violation,
        drag_m2_kg=drag,
        iterations=fit.iterations,
    )


def worker(sender, args):
    try:
        result = solve(*args)
    except (tc.FitError, _native.NumericalError) as exc:
        reason = str(exc)
        infeasible = any(
            term in reason.lower()
            for term in ("infeasib", "violates physical bounds", "disjoint pointing")
        )
        result = dict(
            status="infeasible" if infeasible else "solver_failure", reason=reason
        )
    except Exception as exc:
        sender.send((False, f"{type(exc).__name__}: {exc}"))
        return
    sender.send((True, result))


def evaluate(day, settings, receipts, timeout_s):
    key = receipts.key([day.stamps, asdict(settings)])
    path = key.with_suffix(".oem")
    cached = receipts.get(key)
    if cached is not None:
        if "oem" in cached and sha256(path) != cached["oem_sha256"]:
            raise ValueError(f"stored OEM changed: {path}")
        return cached
    begin = time.monotonic()
    row = dict(
        **day.metadata,
        solver=settings.solver,
        **asdict(settings),
        tier=None
        if settings.pointings
        else fd.burst_tier(12, day.metadata["prior_age_h"]),
    )
    try:
        result = bounded_fit(
            (
                day.rates,
                day.angles if settings.pointings else None,
                day.start,
                day.tle,
                settings,
                path,
                day.number,
            ),
            target=worker,
            timeout_s=timeout_s,
        )
    except CaseLimit as exc:
        result = dict(status="compute_limit", reason=str(exc))
    row.update(result, runtime_s=time.monotonic() - begin)
    if "oem" in result:
        times = fd.next_hour(datetime.fromisoformat(row["delivery_epoch"]))
        arc = tc.EstimateArc.from_oem(path)
        samples = fd.compare_oem(key.stem, arc, day.ref, times)
        row.update(
            fd.position_metrics([s["error_km"] for s in samples]),
            status="qualified"
            if row["reference_minutes"] == 60
            else "reference_unsupported",
            oem=str(path.relative_to(receipts.directory.parent.parent)),
            oem_sha256=sha256(path),
        )
    receipts.save(key, row)
    return row


def rank(rows):
    scores = [r["rmse_km"] for r in rows if "rmse_km" in r]
    return (
        -len(scores),
        max(scores, default=math.inf),
        mean(scores) if scores else math.inf,
    )


def evaluate_cases(cases, receipts, args):
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {
            pool.submit(evaluate, day, p, receipts, args.timeout): (label, p.solver)
            for day, label, p in cases
        }
        for future in as_completed(pending):
            label, solver = pending[future]
            row = dict(profile=label, **future.result())
            rows.append(row)
            print(
                solver,
                label,
                f"FOREST-{row['spacecraft']}",
                row["status"],
                row.get("rmse_km", ""),
                flush=True,
            )
    return sorted(rows, key=lambda r: (r["solver"], r["profile"], r["spacecraft"]))


def selection(rows, profiles):
    selected = {}
    for solver, settings in profiles.items():
        grouped = {
            k: [r for r in rows if r["solver"] == solver and r["profile"] == k]
            for k in settings
        }
        label = min(grouped, key=lambda k: rank(grouped[k]))
        n, worst, avg = rank(grouped[label])
        selected[solver] = dict(
            profile=label,
            settings=asdict(settings[label]),
            delivered=-n,
            worst_km=worst if n else None,
            mean_km=avg if n else None,
            complete_profiles=sum(
                rank(rr)[0] == -len(TRAIN) for rr in grouped.values()
            ),
        )
    return selected


def training_cases(profiles, days, controls):
    control_cases = [
        (day, label, profiles[solver][label])
        for solver, labels in controls.items()
        for label in labels
        for day in days
    ]
    robust_cases = []
    # Interleave solvers so expensive constrained fits do not delay all LM results.
    for label in profiles["contact_bias"]:
        for solver, settings in profiles.items():
            if label not in controls[solver]:
                robust_cases.extend((day, label, settings[label]) for day in days)
    return control_cases, robust_cases


def study_manifest(profiles, timeout_s):
    return dict(
        software=implementation_manifest(),
        seed=SEED,
        trials=TRIALS,
        fov_diameter_deg=CONE_DEG,
        timeout_s=timeout_s,
        memory_mib=LIMITS["fit_memory_mib"],
        design={s: {k: asdict(p) for k, p in pp.items()} for s, pp in profiles.items()},
        source={
            p.name: sha256(p)
            for p in [
                Path(__file__),
                Path(fd.__file__),
                Path(__file__).with_name("forest_study.py"),
            ]
        },
    )


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads(Path("artifacts/forest-profile/frozen.json").read_text())
    published = json.loads(Path("docs/forest-profile/profile.json").read_text())
    if published["freeze_sha256"] != sha256("artifacts/forest-profile/frozen.json"):
        raise ValueError("previous frozen profile differs from published profile")
    profiles = {s: candidates(s, old["profile"]) for s in SOLVERS}
    days = [Window.load(n) for n in TRAIN]
    context = study_manifest(profiles, args.timeout)
    receipts = Receipts(out / "receipts", context)
    controls = {"contact_bias": ("l2", "frozen_huber"), "constrained": ("l2",)}
    control_cases, robust_cases = training_cases(profiles, days, controls)
    rows = evaluate_cases(control_cases, receipts, args)
    write_rows(out / "training-controls.csv", rows)
    rows += evaluate_cases(robust_cases, receipts, args)
    write_rows(out / "trials.csv", rows)
    winners = selection(rows, profiles)
    freeze = dict(
        training_inputs={str(d.number): d.stamps for d in days},
        context=context,
        selected=winners,
        trials_sha256=sha256(out / "trials.csv"),
    )
    write_json(out / "frozen.json", freeze)
    print("Frozen", winners, flush=True)
    held = Window.load(HOLDOUT)
    # Run selected profiles once; reuse the same fit when a control wins.
    hold_rows = evaluate_cases(
        [
            (held, k, profiles[s][k])
            for s in SOLVERS
            for k in dict.fromkeys((*controls[s], winners[s]["profile"]))
        ],
        receipts,
        args,
    )
    write_rows(out / "holdout.csv", hold_rows)
    products = [
        r for r in rows + hold_rows if r["profile"] == winners[r["solver"]]["profile"]
    ]
    write_rows(out / "products.csv", products)
    doppler = [r for r in products if r["solver"] == "contact_bias"]
    benchmarks = [
        fd.benchmark(doppler, "MS1-C", winners["contact_bias"]["profile"], policy)
        for policy in ("qualified_gnss", "complete_oem")
    ]
    write_rows(out / "benchmarks.csv", benchmarks)
    write_json(
        out / "evaluation.json",
        dict(
            freeze_sha256=sha256(out / "frozen.json"),
            holdout=held.stamps,
            outcomes={
                s: dict(Counter(r["status"] for r in products if r["solver"] == s))
                for s in SOLVERS
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=LIMITS["fit_timeout_s"])
    run(parser.parse_args())
