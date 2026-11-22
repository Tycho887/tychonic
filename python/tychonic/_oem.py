"""Reader for the Earth/GCRF/UTC single-segment KVN OEM emitted by Tychonic."""

from pathlib import Path

import numpy as np

from . import _native
from .verification import EstimateArc


def _section(lines, start, end):
    try:
        first = lines.index(start)
        last = lines.index(end, first + 1)
    except ValueError as error:
        raise ValueError(f"incomplete OEM section {start}") from error
    return lines[:first], lines[first + 1 : last], lines[last + 1 :]


def _field(line):
    key, sep, value = line.partition("=")
    if not sep or not value.strip():
        raise ValueError(f"invalid OEM field: {line}")
    return key.strip(), value.strip()


def _fields(lines):
    result = dict(map(_field, lines))
    if len(result) != len(lines):
        raise ValueError("duplicate OEM metadata field")
    return result


def _epoch(label):
    return _native.roundtrip_time(label)


def _covariances(lines):
    matrices = {}
    for start in range(0, len(lines), 8):
        header, frame, *rows = lines[start : start + 8]
        key, value = _field(header)
        if key != "EPOCH" or _field(frame) != ("COV_REF_FRAME", "GCRF"):
            raise ValueError("expected a GCRF OEM covariance epoch")
        epoch = _epoch(value)
        if epoch in matrices or len(rows) != 6:
            raise ValueError("duplicate or incomplete OEM covariance")
        matrix = np.empty((6, 6))
        for i, row in enumerate(rows):
            items = row.split()
            if len(items) != i + 1:
                raise ValueError("expected lower-triangular OEM covariance")
            matrix[i, : i + 1] = matrix[: i + 1, i] = [float(v) * 1e6 for v in items]
        matrices[epoch] = matrix
    return matrices


def _metadata(header, metadata):
    header, meta = _fields(header), _fields(metadata)
    if header.get("CCSDS_OEM_VERS") != "2.0":
        raise ValueError("expected CCSDS OEM version 2.0")
    if tuple(meta.get(k) for k in ("CENTER_NAME", "REF_FRAME", "TIME_SYSTEM")) != (
        "EARTH",
        "GCRF",
        "UTC",
    ):
        raise ValueError("expected Earth/GCRF/UTC OEM")
    return header, meta


def _samples(data):
    covariances = {}
    if "COVARIANCE_START" in data:
        data, rows, trailing = _section(data, "COVARIANCE_START", "COVARIANCE_STOP")
        if trailing:
            raise ValueError("unexpected data after OEM covariance section")
        covariances = _covariances(rows)
    times, states = [], []
    for line in data:
        items = line.split()
        if len(items) != 7:
            raise ValueError("expected an epoch and six OEM state components")
        times.append(_epoch(items[0]))
        states.append([float(v) * 1000 for v in items[1:]])
    return times, states, covariances


def read_oem(path):
    lines = [
        s.strip()
        for s in Path(path).read_text(encoding="utf-8").splitlines()
        if s.strip() and not s.lstrip().startswith("COMMENT")
    ]
    header, metadata, data = _section(lines, "META_START", "META_STOP")
    header, meta = _metadata(header, metadata)
    times, states, covariances = _samples(data)
    try:
        arc = EstimateArc(
            times,
            states,
            covariances,
            meta["OBJECT_NAME"],
            meta["OBJECT_ID"],
            header["ORIGINATOR"],
        )
        bounds = (_epoch(meta["START_TIME"]), _epoch(meta["STOP_TIME"]))
    except KeyError as error:
        raise ValueError(f"missing OEM metadata field {error}") from error
    if bounds != (arc.epochs[0], arc.epochs[-1]):
        raise ValueError("OEM coverage differs from sample epochs")
    return arc
