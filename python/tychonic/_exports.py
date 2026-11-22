"""Observation and ephemeris interchange in service-independent units."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from . import _native

_COLUMNS = (
    "doppler_hz",
    "phase_difference_rad",
    "differential_doppler_hz",
    "azimuth_rad",
    "elevation_rad",
)


def to_polars(job):
    import polars as pl

    frames = []
    for index, batch in enumerate(job.batches):
        samples = batch.samples
        n = len(samples.epochs)
        cov = np.asarray(batch.covariance)
        table = dict(
            batch_index=[index] * n,
            spacecraft_id=str(job.spacecraft_id),
            contact_id=str(samples.contact_id),
            antenna_id=samples.station.antenna_id,
            epoch=list(samples.epochs),
            carrier_hz=samples.carrier_hz,
            observation_id=samples.observation_ids,
            lock_state=samples.lock_state,
            ebn0_db=samples.ebn0_db,
            latitude_deg=samples.station.latitude_deg,
            longitude_deg=samples.station.longitude_deg,
            altitude_m=samples.station.altitude_m,
            covariance=list(np.broadcast_to(cov, (n, *cov.shape[-2:])).tolist()),
        )
        table.update({k: getattr(batch, k) for k in _COLUMNS})
        for k in ("phase_baseline_enu_m", "differential_baseline_enu_m"):
            b = getattr(batch, k)
            table[k] = None if b is None else np.broadcast_to(b, (n, 3)).tolist()
        frames.append(pl.DataFrame(table))
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _metadata(value):
    if not isinstance(value, str) or not value.strip() or value.splitlines() != [value]:
        raise ValueError("CCSDS metadata requires nonempty single-line text")
    return value


def _utc(value):
    return _native.roundtrip_time(value).removesuffix("Z")


def oem(estimate, epochs, forces, name, object_id, originator):
    times = [_utc(t) for t in epochs]
    if not times or times != sorted(set(times)):
        raise ValueError("OEM epochs must be nonempty and strictly chronological")
    states = np.asarray(_native.arc(*estimate._export_args(epochs, forces)))
    epoch = _utc(estimate.epoch)
    covariances = {}
    if estimate.covariance is not None and times[0] <= epoch <= times[-1]:
        covariances[epoch] = estimate.orbital_marginal().covariance_si
    return render_oem(times, states, covariances, name, object_id, originator)


def render_oem(epochs, states, covariances, name, object_id, originator):
    times = [_utc(t) for t in epochs]
    creation = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")
    lines = [
        "CCSDS_OEM_VERS = 2.0",
        f"CREATION_DATE = {creation}",
        f"ORIGINATOR = {_metadata(originator)}",
        "META_START",
        f"OBJECT_NAME = {_metadata(name)}",
        f"OBJECT_ID = {_metadata(object_id)}",
        "CENTER_NAME = EARTH",
        "REF_FRAME = GCRF",
        "TIME_SYSTEM = UTC",
        f"START_TIME = {times[0]}",
        f"STOP_TIME = {times[-1]}",
        "META_STOP",
    ]
    lines.extend(
        t + " " + " ".join(format(v, ".17g") for v in row)
        for t, row in zip(times, np.asarray(states) / 1000, strict=True)
    )
    if covariances:
        lines.append("COVARIANCE_START")
        for epoch, matrix in sorted(covariances.items()):
            lines.extend([f"EPOCH = {_utc(epoch)}", "COV_REF_FRAME = GCRF"])
            covariance = np.asarray(matrix) / 1e6
            lines.extend(
                " ".join(format(v, ".17g") for v in row[: i + 1])
                for i, row in enumerate(covariance)
            )
        lines.append("COVARIANCE_STOP")
    return "\n".join(lines) + "\n"
