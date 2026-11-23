"""Tune a native contact profile on three FOREST spacecraft-days and freeze it."""

import argparse
import csv
import hashlib
import json
import math
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import optuna
import satkit
import tychonic as tc

from .forest_pilot import UNCERTAINTY, identifier, load_day, sha256, tracking

TRAIN = (16, 17, 18)
HOLDOUT = 19
SEED = 20260503
TRIALS = 48
LIMITS = dict(fit_timeout_s=75, fit_memory_mib=900)


@dataclass(frozen=True)
class Profile:
    loss: str = "l2"
    strong_hz: float = 750.0
    weak_hz: float = 750.0
    f_scale: float = 1.0


def write_json(path, record):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=dict.fromkeys(k for r in rows for k in r)
        )
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(record):
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class Receipts:
    def __init__(self, directory, context):
        self.directory = directory / fingerprint(context)
        self.directory.mkdir(parents=True, exist_ok=True)

    def key(self, description):
        return self.directory / (fingerprint(description) + ".json")

    def get(self, key):
        return json.loads(key.read_text()) if key.exists() else None

    def save(self, key, row):
        write_json(key, row)


class CaseLimit(RuntimeError):
    pass


def implementation_manifest():
    package = Path(tc.__file__).parent
    data = Path(os.environ["SATKIT_DATA"])
    return dict(
        packages={k: version(k) for k in ("tychonic", "satkit", "numpy", "polars")},
        satkit_build=satkit.utils.githash(),
        code={
            p.name: sha256(p)
            for p in [
                *package.glob("*.py"),
                *package.glob("_native*.so"),
                Path(__file__).with_name("forest_pilot.py"),
            ]
        },
        satkit_data={
            p.name: sha256(p)
            for p in sorted(data.iterdir())
            if p.is_file() and not p.name.endswith((".http-cache", ".sha256-verified"))
        },
    )


def fit_day(data, start, cutoff, tle, profile):
    job = tracking(data, profile)
    seed = tc.StateEstimate.from_tle(tle, at=start, uncertainty=UNCERTAINTY)
    solver = tc.ContactBiasFit(loss=profile.loss, f_scale=profile.f_scale)
    fit = tc.ODProblem(
        job, initial_guess=seed, profile=solver, force_model=tc.ForceModel()
    ).solve(output_epoch=cutoff)
    state = fit.estimate
    if state.epoch != cutoff or datetime.fromisoformat(
        fit.last_contributing_epoch
    ) > datetime.fromisoformat(cutoff):
        raise ValueError("fit violates scoring cutoff")
    weights = np.ones(len(data)) if fit.doppler_weights is None else fit.doppler_weights
    rows = []
    offset = 0
    for batch in job.batches:
        n = len(batch.samples.epochs)
        w = weights[offset : offset + n]
        rows.append(
            dict(
                contact=str(batch.samples.contact_id),
                antenna=batch.samples.station.antenna_id,
                epochs=n,
                weight_sum=float(w.sum()),
                weight_median=float(np.median(w)),
                below_half=int((w < 0.5).sum()),
                precision_sum_hz_inv2=float((w / batch.covariance[:, 0, 0]).sum()),
            )
        )
        offset += n
    return dict(
        state=np.r_[state.position_m, state.velocity_m_s].tolist(),
        iterations=fit.iterations,
        rss=fit.whitened_rss,
        cost=fit.objective_cost,
        coast_h=(
            datetime.fromisoformat(cutoff)
            - datetime.fromisoformat(fit.last_contributing_epoch)
        ).total_seconds()
        / 3600,
        weights=rows,
    )


def worker(sender, args):
    try:
        sender.send((True, fit_day(*args)))
    except (ArithmeticError, ValueError, RuntimeError, MemoryError) as exc:
        sender.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        sender.close()


def bounded_fit(args, *, target=worker, timeout_s=LIMITS["fit_timeout_s"]):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=target, args=(writer, args))
    proc.start()
    writer.close()
    try:
        deadline = time.monotonic() + timeout_s
        while not reader.poll(0.1):
            if time.monotonic() >= deadline:
                raise CaseLimit("fit exceeded wall time budget")
            try:
                info = Path(f"/proc/{proc.pid}/status").read_text()
            except FileNotFoundError:
                continue
            rss = next(
                (
                    int(line.split()[1])
                    for line in info.splitlines()
                    if line.startswith("VmRSS:")
                ),
                0,
            )
            if rss > 1024 * LIMITS["fit_memory_mib"]:
                raise CaseLimit("fit exceeded RSS budget")
        try:
            ok, row = reader.recv()
        except EOFError as exc:
            raise RuntimeError(
                f"fit worker exited without a result, exit {proc.exitcode}"
            ) from exc
        if not ok:
            raise RuntimeError(row)
        return row
    finally:
        reader.close()
        if proc.is_alive():
            proc.kill()
        proc.join()
        proc.close()


def evaluate(day, profile, receipts, screened=False):
    data = day.data.filter("keep") if screened else day.data
    key = receipts.key([day.stamps, asdict(profile), identifier(data)])
    cached = receipts.get(key)
    if cached is not None:
        return cached
    row = dict(
        spacecraft=day.number,
        **asdict(profile),
        epochs=len(data),
        contacts=data["contact_id"].n_unique(),
        offered=len(day.data),
        obs=identifier(data),
        cutoff=day.cutoff,
    )
    start = time.monotonic()
    try:
        result = bounded_fit((data, day.start, day.cutoff, day.tle, profile))
        x = np.array(result["state"])
        state = tc.StateEstimate(day.cutoff, x[:3], x[3:])
        delta = state - day.ref
        score = dict(
            position_m=float(delta.position_norm_m[0]),
            velocity_m_s=float(delta.velocity_norm_m_s[0]),
            position_rtn_m=delta.position_rtn_m[0].tolist(),
            velocity_rtn_m_s=delta.velocity_rtn_m_s[0].tolist(),
        )
        if not math.isfinite(score["position_m"]):
            raise ValueError("nonfinite GNSS score")
        row.update(result, **score, status="converged")
    except CaseLimit as exc:
        row.update(status="compute_limit", error=str(exc))
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        row.update(status="fit_failed", error=str(exc))
    row["runtime_s"] = time.monotonic() - start
    receipts.save(key, row)
    return row


def suggest(trial):
    return Profile(
        trial.suggest_categorical("loss", ["huber", "cauchy"]),
        trial.suggest_float("strong_hz", 150, 1500, log=True),
        trial.suggest_float("weak_hz", 3000, 50000, log=True),
        trial.suggest_float("f_scale", 0.75, 4, log=True),
    )


def compact(row):
    return {k: v for k, v in row.items() if k not in ("weights", "state")}


def train(days, receipts, out, context):
    if tuple(d.number for d in days) != TRAIN:
        raise ValueError("training requires exactly FOREST-16, 17 and 18")
    trials = []

    def objective(trial):
        p = suggest(trial)
        rows = [evaluate(day, p, receipts) for day in days]
        qualified = all(row["status"] == "converged" for row in rows)
        score = mean(row["position_m"] for row in rows) if qualified else None
        trials.extend(
            dict(trial=trial.number, mean_m=score, **compact(r)) for r in rows
        )
        write_rows(out / "trials.csv", trials)
        if not qualified:
            raise optuna.TrialPruned("at least one spacecraft-day failed")
        return score

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=TRIALS, n_jobs=1)
    completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
    if not completed:
        raise RuntimeError("no qualifying profile; held-out spacecraft remains unused")
    best = study.best_trial
    return dict(
        profile=best.params,
        trial=best.number,
        mean_m=best.value,
        qualified=len(completed),
        train=list(TRAIN),
        holdout=HOLDOUT,
        study=context,
        trials_sha256=sha256(out / "trials.csv"),
        training_inputs={str(d.number): d.stamps for d in days},
    )


def controls(profile):
    return {
        "baseline": (Profile(), False),
        "quality_l2": (replace(profile, loss="l2", f_scale=1), False),
        "constant_robust": (replace(profile, strong_hz=750, weak_hz=750), False),
        "tuned": (profile, False),
        "screened": (Profile(), True),
    }


def compare(days, profile, receipts, out):
    scores, weights = [], []
    for day in days:
        for name, (p, screened) in controls(profile).items():
            row = evaluate(day, p, receipts, screened)
            scores.append(dict(mode=name, **compact(row)))
            weights.extend(
                dict(spacecraft=day.number, mode=name, **w)
                for w in row.get("weights", [])
            )
    write_rows(out / "comparison.csv", scores)
    write_rows(out / "contact-weights.csv", weights)


def verify_replay(days, record, receipts):
    profile = Profile(**record["profile"])
    scores = []
    for day in days:
        selected = evaluate(day, profile, receipts)
        if selected["status"] != "converged":
            raise ValueError("frozen profile did not converge on replay")
        replay = bounded_fit((day.data, day.start, day.cutoff, day.tle, profile))
        np.testing.assert_allclose(
            replay["state"], selected["state"], rtol=0.0, atol=1e-7
        )
        scores.append(selected["position_m"])
    if not math.isclose(mean(scores), record["mean_m"], rel_tol=1e-12):
        raise ValueError(
            "frozen profile does not reproduce the selected training score"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--input", type=Path, default=Path("validation"))
    parser.add_argument("--pilot", type=Path, default=Path("artifacts/forest-results"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/forest-profile"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    context = dict(
        software=implementation_manifest(),
        optuna=version("optuna"),
        seed=SEED,
        trials=TRIALS,
        limits=LIMITS,
        runner=sha256(__file__),
    )
    receipts = Receipts(out / "receipts", context)
    frozen = out / "frozen.json"
    if args.phase == "train":
        if frozen.exists():
            parser.error("profile already frozen; select a new output for a new study")
        days = [load_day(args.input, args.pilot, n) for n in TRAIN]
        record = train(days, receipts, out, context)
        write_json(frozen, record)
    else:
        record = json.loads(frozen.read_text())
        if record["study"] != context or record["trials_sha256"] != sha256(
            out / "trials.csv"
        ):
            raise ValueError("study code, runtime or trials differ from freeze")
        days = [load_day(args.input, args.pilot, n) for n in TRAIN]
        if fingerprint({str(d.number): d.stamps for d in days}) != fingerprint(
            record["training_inputs"]
        ):
            raise ValueError("training inputs differ from freeze")
        verify_replay(days, record, receipts)
        held_out = load_day(args.input, args.pilot, HOLDOUT)
        compare([*days, held_out], Profile(**record["profile"]), receipts, out)
        write_json(
            out / "evaluation.json",
            dict(freeze_sha256=sha256(frozen), holdout=held_out.stamps),
        )


if __name__ == "__main__":
    main()
