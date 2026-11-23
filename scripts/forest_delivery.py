"""Replay FOREST deliveries using the next-hour metrics in SSA-26-10-30 A/B."""

import argparse
import json
import time
from bisect import bisect_left
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl
import satkit
import tychonic as tc

from .forest_pilot import DOPPLER, EBN0, UNCERTAINTY, identifier, load_day, sha256
from .forest_pilot import tracking as joint_tracking
from .forest_study import HOLDOUT, TRAIN, Profile, fingerprint, write_rows

TIERS = {
    "MS1-A": (2, 5),
    "MS1-B": (5, 10),
    "MS1-C": (10, 20),
    "MS1-D": (8, 15),
    "MS1-E": (15, 30),
}


def utc(t):
    return t.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def next_hour(t0):
    return [t0 + timedelta(minutes=k) for k in range(1, 61)]


def position_metrics(errors_km):
    errors = np.asarray(errors_km, dtype=float)
    if errors.shape != (60,) or not np.isfinite(errors).all():
        raise ValueError("next-hour metrics require 60 finite 3D error magnitudes")
    return dict(
        rmse_km=float(np.sqrt(np.mean(errors**2))),
        peak_km=float(errors.max()),
        horizon_km=float(errors[-1]),
    )


def percentiles(values):
    ordered = sorted(values)
    return {
        f"p{p}_km": ordered[(p * len(ordered) + 99) // 100 - 1] if ordered else None
        for p in (50, 90, 95)
    }


def burst_tier(hours, age_h):
    if hours == 12 and 0 <= age_h < 24:
        return "MS1-C"
    if hours == 24 and age_h > 48:
        return "MS1-E"
    return None


@dataclass
class Reference:
    arc: tc.EstimateArc
    fixes: list
    gap_classes: list

    @classmethod
    def load(cls, directory, number):
        hashes = json.loads((directory / "manifest.json").read_text())["files"]
        for name in ("reference.json", "gnss_updates.parquet"):
            if sha256(directory / name) != hashes[name]:
                raise ValueError(f"changed reference input {directory / name}")
        metadata = json.loads((directory / "reference.json").read_text())
        updates = pl.read_parquet(directory / "gnss_updates.parquet").filter("accepted")
        epochs = [metadata["seed_epoch"], *updates["epoch"]]
        return cls(
            tc.EstimateArc.from_oem(directory / f"FOREST-{number}-GNSS.oem"),
            sorted(map(datetime.fromisoformat, epochs)),
            sorted((g["limit_s"], g["eligible"]) for g in metadata["gap_classes"]),
        )

    def support(self, epoch):
        i = bisect_left(self.fixes, epoch)
        if i < len(self.fixes) and self.fixes[i] == epoch:
            gap = 0.0
        elif i == 0 or i == len(self.fixes):
            return False, None
        else:
            gap = (self.fixes[i] - self.fixes[i - 1]).total_seconds()
        return next((ok for limit, ok in self.gap_classes if gap <= limit), False), gap


def doppler_rows(raw):
    fields = [DOPPLER, EBN0, "station_lat", "station_lon", "station_alt"]
    data = (
        raw.filter(
            (pl.col("lr1_receiver1_carrierLockState") == "Locked")
            & pl.all_horizontal(pl.col(fields + ["expected_frequency"]).is_finite())
            & (pl.col("expected_frequency") > 0)
        )
        .select(
            "timestamp",
            "contact_id",
            "antenna",
            "spacecraft_id",
            "expected_frequency",
            *fields,
        )
        .unique()
        .sort("timestamp", "contact_id", "antenna")
        .with_columns(
            obs_id=pl.concat_str(
                ["contact_id", "antenna", pl.col("timestamp").cast(pl.Int64)],
                separator="/",
            ),
            timestamp=pl.col("timestamp").dt.cast_time_unit("us"),
        )
    )
    if data["obs_id"].n_unique() != len(data):
        raise ValueError("conflicting Doppler rows at the same source epoch")
    return data


def doppler_tracking(data, profile):
    job = tc.TrackingData(UUID(data["spacecraft_id"][0]))
    for group in data.partition_by(["contact_id", "antenna"], maintain_order=True):
        first = group.row(0, named=True)
        station = tc.GroundStation(
            first["antenna"],
            first["station_lat"],
            first["station_lon"],
            first["station_alt"],
        )
        quality = group[EBN0].to_numpy()
        samples = tc.ContactSamples(
            UUID(first["contact_id"]),
            station,
            list(map(utc, group["timestamp"])),
            carrier_hz=first["expected_frequency"],
            ebn0_db=quality,
            observation_ids=group["obs_id"].to_list(),
        )
        job.add_doppler(
            samples,
            group[DOPPLER].to_numpy(),
            sigma_hz=np.where(quality >= 10, profile.strong_hz, profile.weak_hz),
        )
    return job


def forecast(day, data, profile, channels, t0, epochs):
    tracking = doppler_tracking if channels == "doppler" else joint_tracking
    model = tc.ForceModel()
    problem = tc.ODProblem(
        tracking(data, profile),
        initial_guess=tc.StateEstimate.from_tle(
            day.tle, at=day.start, uncertainty=UNCERTAINTY
        ),
        profile=tc.ContactBiasFit(loss=profile.loss, f_scale=profile.f_scale),
        force_model=model,
    )
    fit = problem.solve(output_epoch=utc(t0))
    if datetime.fromisoformat(fit.last_contributing_epoch) != t0:
        raise ValueError("delivery differs from last contributing measurement")
    return fit.estimate.to_arc([utc(t0), *map(utc, epochs)], force_model=model)


def compare_oem(product_id, arc, reference, epochs):
    samples = []
    for k, epoch in enumerate(epochs, 1):
        label = utc(epoch)
        ok, gap = reference.support(epoch)
        sample = dict(
            product_id=product_id,
            minute=k,
            epoch=label,
            reference_qualified=ok,
            gnss_bracket_s=gap,
            error_km=None,
        )
        if reference.arc.epochs[0] <= label <= reference.arc.epochs[-1]:
            delta = (
                arc.at(label).position_m - reference.arc.at(label).position_m
            ) / 1e3
            sample.update(zip(("dx_km", "dy_km", "dz_km"), delta, strict=True))
            sample["error_km"] = float(np.linalg.norm(delta))
        samples.append(sample)
    return samples


@dataclass
class AssignedPrior:
    epoch: datetime
    first_seen: datetime
    contact_starts: dict

    @classmethod
    def from_telemetry(cls, raw, tle):
        assigned = raw.filter(
            (pl.col("tle_line1") == tle[0]) & (pl.col("tle_line2") == tle[1])
        )
        starts = raw.group_by("contact_id").agg(pl.col("timestamp").min())
        epoch = satkit.TLE.from_lines(list(tle))[0].epoch.to_datetime()
        return cls(epoch, assigned["timestamp"].min(), dict(starts.iter_rows()))


def product(day, data, prior, reference, case, profile, out):
    hours, channels, mode = case
    start = datetime.fromisoformat(day.start)
    end = start + timedelta(hours=hours)
    data = data.filter(pl.col("timestamp").is_between(start, end))
    product_id = f"FOREST-{day.number}-{hours}h-{channels}-{mode}"
    passes = data["contact_id"].n_unique()
    row = dict(
        product_id=product_id,
        spacecraft=day.number,
        window_h=hours,
        channels=channels,
        profile=mode,
        product_class="OEM",
        passes=passes,
        rows=len(data),
        window_start=utc(start),
        window_end=utc(end),
        tle_epoch=utc(prior.epoch),
        prior_first_seen=utc(prior.first_seen),
        selection_sha256=identifier(data),
        delivery_latency_s=None,
    )
    if data.is_empty():
        return dict(row, status="no_observations"), []
    first, t0 = data["timestamp"].min(), data["timestamp"].max()
    first_pass = min(prior.contact_starts[c] for c in data["contact_id"].unique())
    age_h = (first - prior.epoch).total_seconds() / 3600
    tier = burst_tier(hours, age_h) if channels == "doppler" else None
    row.update(
        first_measurement=utc(first),
        delivery_epoch=utc(t0),
        acquisition_h=(t0 - first).total_seconds() / 3600,
        prior_age_h=age_h,
        prior_age_at_delivery_h=(t0 - prior.epoch).total_seconds() / 3600,
        first_pass_record=utc(first_pass),
        prior_seen_before_pass=prior.first_seen < first_pass,
        prior_seen_before_lock=prior.first_seen < first,
        tier=tier,
        forecast_h=1,
    )
    epochs = next_hour(t0)
    begin = time.monotonic()
    try:
        arc = forecast(day, data, profile, channels, t0, epochs)
    except tc.FitError as exc:
        return dict(row, status="fit_failed", reason=str(exc)), []
    path = out / f"{product_id}.oem"
    arc.write_oem(
        path,
        object_name=f"FOREST-{day.number}",
        object_id=data["spacecraft_id"][0],
        originator="Tychonic",
    )
    row.update(
        oem=path.name,
        covariance_available=bool(arc.covariances),
        fit_and_export_s=time.monotonic() - begin,
    )
    samples = compare_oem(product_id, tc.EstimateArc.from_oem(path), reference, epochs)
    supported = sum(
        s["reference_qualified"] and s["error_km"] is not None for s in samples
    )
    row.update(
        reference_minutes=supported,
        status="qualified" if supported == 60 else "reference_unsupported",
    )
    if all(s["error_km"] is not None for s in samples):
        row.update(position_metrics([s["error_km"] for s in samples]))
    return row, samples


def scorable(rows, policy):
    if policy == "qualified_gnss":
        return [r for r in rows if r["status"] == "qualified"]
    if policy == "complete_oem":
        return [r for r in rows if "rmse_km" in r]
    raise ValueError(f"unknown reference policy {policy!r}")


def summarize(rows, policy):
    first = rows[0]
    products = scorable(rows, policy)
    return dict(
        window_h=first["window_h"],
        channels=first["channels"],
        profile=first["profile"],
        reference_policy=policy,
        attempted=len(rows),
        delivered=sum("oem" in r for r in rows),
        scored=len(products),
        **percentiles([r["rmse_km"] for r in products]),
    )


def benchmark(rows, tier, mode, policy):
    attempts = [r for r in rows if r.get("tier") == tier and r["profile"] == mode]
    prior_evidence = (
        "prior_seen_before_pass"
        if policy == "qualified_gnss"
        else "prior_seen_before_lock"
    )
    eligible = [
        r for r in scorable(attempts, policy) if r["passes"] >= 3 and r[prior_evidence]
    ]
    metrics = percentiles([r["rmse_km"] for r in eligible])
    nominal, bound = TIERS[tier]
    status = "no_eligible_products"
    if eligible:
        passed = metrics["p50_km"] <= nominal and metrics["p95_km"] <= bound
        status = "met" if passed else "missed"
        if policy == "complete_oem":
            status = (
                "within_limits_exploratory" if passed else "exceeds_limits_exploratory"
            )
    return dict(
        tier=tier,
        profile=mode,
        reference_policy=policy,
        attempted=len(attempts),
        eligible=len(eligible),
        p50_limit_km=nominal,
        p95_limit_km=bound,
        **metrics,
        status=status,
    )


def run(args):
    spec = json.loads(args.profile.read_text())
    freeze = args.study / "frozen.json"
    if sha256(freeze) != spec["freeze_sha256"]:
        raise ValueError("frozen training record differs from the published profile")
    record = json.loads(freeze.read_text())
    evaluation = json.loads((args.study / "evaluation.json").read_text())
    if evaluation["freeze_sha256"] != spec["freeze_sha256"]:
        raise ValueError("holdout record refers to a different freeze")
    expected = {**record["training_inputs"], str(HOLDOUT): evaluation["holdout"]}
    tuned = Profile(**record["profile"])
    profiles = {"baseline": Profile(), "tuned": tuned}
    cases = [
        (24, "joint", "baseline"),
        (24, "joint", "tuned"),
        (12, "joint", "tuned"),
        (12, "doppler", "baseline"),
        (12, "doppler", "tuned"),
    ]
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    rows, minutes = [], []
    for number in (*TRAIN, HOLDOUT):
        day = load_day(args.input, args.pilot, number)
        if fingerprint(day.stamps) != fingerprint(expected[str(number)]):
            raise ValueError(f"FOREST-{number} inputs differ from the frozen study")
        reference = Reference.load(args.pilot / f"forest{number}", number)
        raw = pl.read_parquet(args.input / f"forest{number}.parquet")
        doppler = doppler_rows(raw)
        prior = AssignedPrior.from_telemetry(raw, day.tle)
        for case in cases:
            _, channels, mode = case
            data = doppler if channels == "doppler" else day.data
            row, samples = product(
                day, data, prior, reference, case, profiles[mode], out
            )
            rows.append(row)
            minutes.extend(samples)
    write_rows(out / "products.csv", rows)
    write_rows(out / "minutes.csv", minutes)
    policies = ("qualified_gnss", "complete_oem")
    write_rows(
        out / "cohorts.csv",
        [
            summarize(
                [r for r in rows if (r["window_h"], r["channels"], r["profile"]) == c],
                policy,
            )
            for c in cases
            for policy in policies
        ],
    )
    write_rows(
        out / "benchmarks.csv",
        [
            benchmark(rows, tier, mode, policy)
            for tier in TIERS
            for mode in profiles
            for policy in policies
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("input", "validation"),
        ("pilot", "artifacts/forest-results"),
        ("study", "artifacts/forest-profile"),
        ("profile", "docs/forest-profile/profile.json"),
        ("output", "artifacts/forest-delivery"),
    ):
        parser.add_argument(f"--{name}", type=Path, default=Path(default))
    run(parser.parse_args())
