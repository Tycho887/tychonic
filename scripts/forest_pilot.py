"""Read the FOREST pilot's offered epochs and qualified +24 h reference products."""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl
import tychonic as tc

EBN0 = "lr1_receiver1_ebN0"
DOPPLER = "lr1_receiver1_actualCarrierFrequencyOffset"
AZ = "antenna1_position_azimuth"
EL = "antenna1_position_elevation"
UNCERTAINTY = tc.TleAgeUncertainty(
    sigma_at_epoch=(1000, 5000, 1000, 2, 5, 2), sigma_growth_per_day=(0,) * 6
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identifier(data):
    return hashlib.sha256("\n".join(data["obs_id"]).encode()).hexdigest()


@dataclass
class Day:
    number: int
    data: pl.DataFrame
    start: str
    cutoff: str
    tle: tuple
    ref: tc.StateEstimate
    stamps: dict


def endpoint(path, quality=None):
    # Read only the protocol fields. Historical orbit scores are outside the study.
    columns = [
        "case",
        "method",
        "angles",
        "quality",
        "start",
        "cutoff",
        "tle_line1",
        "tle_line2",
        "reference_eligible",
        "selection_sha256",
    ]
    row = pl.read_csv(path, columns=columns).filter(
        (pl.col("case") == "24h")
        & (pl.col("method") == "contact_bias")
        & pl.col("angles")
        & (pl.col("quality") == (quality or "nominal"))
    )
    if len(row) != 1 or not row["reference_eligible"][0]:
        raise ValueError(f"expected one GNSS-qualified +24 h endpoint in {path}")
    return row.row(0, named=True)


def offered(source, edits):
    # Recover the exact raw RF row behind each nanosecond source ID. The edit
    # decision is used exclusively for the historical screened control.
    cols = [
        "contact_id",
        "antenna",
        "spacecraft_id",
        "expected_frequency",
        "station_lat",
        "station_lon",
        "station_alt",
        EBN0,
        DOPPLER,
        AZ,
        EL,
    ]
    raw = (
        pl.read_parquet(
            source, columns=["timestamp", "lr1_receiver1_carrierLockState", *cols]
        )
        .filter(pl.col("lr1_receiver1_carrierLockState") == "Locked")
        .filter(
            pl.all_horizontal(
                pl.col(
                    [EBN0, DOPPLER, AZ, EL, "station_lat", "station_lon", "station_alt"]
                ).is_finite()
            )
            & (pl.col("expected_frequency") > 0)
            & pl.col(EL).is_between(-90, 90)
        )
        .with_columns(
            obs_id=pl.concat_str(
                ["contact_id", "antenna", pl.col("timestamp").cast(pl.Int64)],
                separator="/",
            ),
            timestamp=pl.col("timestamp").dt.cast_time_unit("us"),
        )
        .unique()
    )
    decisions = pl.read_parquet(edits, columns=["obs_id", "keep"])
    data = decisions.join(
        raw, on="obs_id", how="inner", validate="1:1", maintain_order="left"
    )
    if len(data) != len(decisions) or data["keep"].null_count():
        raise ValueError("pilot edits and original observations do not align")
    return data


def load_day(root, pilot, n):
    folder = pilot / f"forest{n}"
    manifest = json.loads((folder / "manifest.json").read_text())
    source = root / f"forest{n}.parquet"
    oem = folder / f"FOREST-{n}-GNSS.oem"
    captured = {
        "rf": sha256(source),
        "oem": sha256(oem),
        "protocol": sha256(folder / "results.csv"),
    }
    expected = {
        "rf": manifest["sources"][source.name],
        "oem": manifest["reference_sha256"],
        "protocol": manifest["files"]["results.csv"],
    }
    if captured != expected:
        raise ValueError("RF, GNSS OEM or eligibility protocol changed since pilot")
    window = endpoint(folder / "results.csv")
    start, cutoff = window["start"], window["cutoff"]
    tle = (window["tle_line1"], window["tle_line2"])
    edits = pilot / f"forest{n}-burst-edits.parquet"
    data = offered(source, edits)
    lo, hi = map(datetime.fromisoformat, (start, cutoff))
    if hi - lo != timedelta(days=1) or not data["timestamp"].is_between(lo, hi).all():
        raise ValueError("offered RF falls outside the scoring window")
    results = pilot / f"forest{n}-burst-results.csv"
    for quality, selected in (
        ("raw_locked", data),
        ("burst_screened", data.filter("keep")),
    ):
        prior = endpoint(results, quality)
        if (
            prior["start"],
            prior["cutoff"],
            prior["tle_line1"],
            prior["tle_line2"],
            prior["selection_sha256"],
        ) != (start, cutoff, *tle, identifier(selected)):
            raise ValueError(f"{quality} selection or seed differs from pilot")
    stamps = dict(
        **captured,
        manifest=sha256(folder / "manifest.json"),
        edits=sha256(edits),
        burst_protocol=sha256(results),
        obs=identifier(data),
        start=start,
        cutoff=cutoff,
        tle=tle,
    )
    return Day(
        n, data, start, cutoff, tle, tc.StateEstimate.from_oem(oem, at=cutoff), stamps
    )


def tracking(data, profile):
    job = tc.TrackingData(UUID(data["spacecraft_id"][0]))
    for group in data.partition_by(["contact_id", "antenna"], maintain_order=True):
        row = group.row(0, named=True)
        station = tc.GroundStation(
            row["antenna"], row["station_lat"], row["station_lon"], row["station_alt"]
        )
        samples = tc.ContactSamples(
            UUID(row["contact_id"]),
            station,
            [
                t.isoformat(timespec="microseconds").replace("+00:00", "Z")
                for t in group["timestamp"]
            ],
            carrier_hz=row["expected_frequency"],
            ebn0_db=group[EBN0].to_numpy(),
            observation_ids=group["obs_id"].to_list(),
        )
        sigma = np.where(samples.ebn0_db >= 10, profile.strong_hz, profile.weak_hz)
        angle_variance = np.deg2rad(0.5) ** 2
        covariance = np.broadcast_to(
            np.diag([1.0, angle_variance, angle_variance]), (len(group), 3, 3)
        ).copy()
        covariance[:, 0, 0] = sigma**2
        job.add_joint(
            tc.ObservationBatch(
                samples=samples,
                covariance=covariance,
                doppler_hz=group[DOPPLER].to_numpy(),
                azimuth_rad=np.deg2rad(group[AZ].to_numpy()),
                elevation_rad=np.deg2rad(group[EL].to_numpy()),
            )
        )
    return job
