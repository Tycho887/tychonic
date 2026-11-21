"""Map high-level observation batches to CCSDS and KSAT TDM products."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from urllib.parse import quote

import numpy as np

from ._exports import _metadata, _utc
from ._tdm import TDM, Header, Observation, Segment, dumps


def _text(field, value):
    try:
        return _metadata(value)
    except ValueError as error:
        raise ValueError(f"{field} requires nonempty single-line text") from error


def _participant(metadata, antenna_id):
    name = metadata.antenna_participants.get(antenna_id)
    return _text(f"antenna_participants[{antenna_id!r}]", name)


def _choice(field, value, options):
    if value not in options:
        raise ValueError(f"{field} must be one of {', '.join(options)}")
    return value


def _finite(field, values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{field} must be finite")
    return values


def _range_rate(batch, metadata, epochs):
    values = _finite(
        "range rate",
        -299792.458
        * np.asarray(batch.doppler_hz, dtype=np.float64)
        / batch.samples.carrier_hz,
    )
    fields = {
        "TIME_SYSTEM": "UTC",
        "PARTICIPANT_1": metadata.spacecraft_participant,
        "PARTICIPANT_2": _participant(metadata, batch.samples.station.antenna_id),
        "MODE": "SEQUENTIAL",
        "PATH": "1,2",
    }
    rows = [
        Observation("DOPPLER_INSTANTANEOUS", epoch, value)
        for epoch, value in zip(epochs, values.tolist(), strict=True)
    ]
    return Segment(fields, rows)


def _angles(batch, metadata, epochs):
    settings = batch.tdm_metadata
    mode = _choice("tracking_mode", settings.tracking_mode, ("PROGRAM", "SCAN", "AUTO"))
    fields = {
        "TIME_SYSTEM": "UTC",
        "PARTICIPANT_1": _participant(metadata, batch.samples.station.antenna_id),
        "PARTICIPANT_2": metadata.spacecraft_participant,
        "RECEIVE_BAND": _choice(
            "receive_band", settings.receive_band, ("S", "X", "Ka")
        ),
        "ANGLE_TYPE": "AZEL",
    }
    azimuths = _finite(
        "azimuth", np.rad2deg(np.asarray(batch.azimuth_rad, dtype=float))
    )
    elevations = _finite(
        "elevation", np.rad2deg(np.asarray(batch.elevation_rad, dtype=float))
    )
    rows = []
    for epoch, az, el in zip(epochs, azimuths, elevations, strict=True):
        rows.append(Observation("ANGLE_1", epoch, az, raw_value=f"{az:.6f}"))
        rows.append(Observation("ANGLE_2", epoch, el, raw_value=f"{el:.6f}"))
    return Segment(fields, rows, metadata_comments=(f"TRACKING_MODE = {mode}",))


def _fdoa(batch, metadata, epochs):
    settings = batch.tdm_metadata
    primary = _participant(metadata, batch.samples.station.antenna_id)
    secondary = _participant(
        metadata, _text("second_antenna_id", settings.second_antenna_id)
    )
    if primary == secondary:
        raise ValueError(
            "second_antenna_id must identify a distinct receiving participant"
        )
    interval = settings.integration_interval_s
    if interval is None or not np.isfinite(interval) or interval <= 0:
        raise ValueError("integration_interval_s must be finite and positive")
    fields = {
        "TIME_SYSTEM": "UTC",
        "PARTICIPANT_1": metadata.spacecraft_participant,
        "PARTICIPANT_2": primary,
        "PARTICIPANT_3": secondary,
        "MODE": "SINGLE_DIFF",
        # CCSDS defines PATH_2 minus PATH_1. Tychonic measures primary minus secondary.
        "PATH_1": "1,3",
        "PATH_2": "1,2",
        "RECEIVE_BAND": _text("receive_band", settings.receive_band),
        "TIMETAG_REF": "RECEIVE",
        "INTEGRATION_INTERVAL": float(interval),
        "INTEGRATION_REF": _choice(
            "integration_ref", settings.integration_ref, ("START", "MIDDLE", "END")
        ),
    }
    values = _finite("differential_doppler_hz", batch.differential_doppler_hz)
    rows = [
        Observation("RECEIVE_FREQ", epoch, value)
        for epoch, value in zip(epochs, values.tolist(), strict=True)
    ]
    return Segment(fields, rows)


_PRODUCTS = {
    "range_rate": ("doppler_hz", _range_rate),
    "angles": ("azimuth_rad", _angles),
    "fdoa": ("differential_doppler_hz", _fdoa),
}


def _selected(products):
    names = (products,) if isinstance(products, str) else products
    selected = {}
    for name in names:
        if name == "phase_difference":
            raise NotImplementedError("phase_difference TDM export is not implemented")
        if name not in _PRODUCTS:
            raise ValueError(f"unknown TDM product {name!r}")
        selected[name] = _PRODUCTS[name]
    return selected


def _chronological_segments(segments):
    rows = [
        (obs, (segment.metadata, segment.metadata_comments))
        for segment in segments
        for obs in segment.observations
    ]
    rows.sort(key=lambda row: row[0].epoch)
    for (metadata, comments), group in groupby(rows, key=itemgetter(1)):
        yield Segment(metadata, [obs for obs, _ in group], metadata_comments=comments)


def _batch_segments(batch, selected, metadata):
    epochs = None
    for product, (channel, encode) in selected.items():
        if getattr(batch, channel) is None:
            continue
        if metadata is None:
            raise ValueError("JobData.tdm_metadata is required")
        if epochs is None:
            epochs = [_utc(epoch) for epoch in batch.samples.epochs]
        yield product, encode(batch, metadata, epochs)


def render(job, metadata, products):
    selected = _selected(products)
    groups = defaultdict(list)
    for index, batch in enumerate(job.batches):
        samples = batch.samples
        try:
            for product, segment in _batch_segments(batch, selected, metadata):
                groups[samples.contact_id, samples.station.antenna_id, product].append(
                    segment
                )
        except ValueError as error:
            raise ValueError(
                f"batch {index} ({samples.station.antenna_id}): {error}"
            ) from error

    if not groups:
        return {}
    documents = {}
    for key, segments in groups.items():
        product = key[2]
        document = TDM(
            _header(metadata, product), list(_chronological_segments(segments))
        )
        precision = 6 if product == "range_rate" else None
        documents[key] = dumps(document, timestamp_precision=precision)
    return documents


def _header(metadata, product):
    _text("spacecraft_participant", metadata.spacecraft_participant)
    if isinstance(metadata.comments, str):
        raise ValueError("comments must be a sequence of individual comment lines")
    comments = [_text("comment", comment) for comment in metadata.comments]
    if product == "angles" and "Antenna Pointing Angles" not in comments:
        comments.insert(0, "Antenna Pointing Angles")
    return Header(
        originator=_text("originator", metadata.originator),
        creation_date=metadata.creation_epoch,
        comments=comments,
    )


def write_files(directory, documents):
    paths = {}
    for (contact, antenna, product), content in documents.items():
        prefix = "" if product == "range_rate" else f"{product}_"
        path = Path(directory) / f"{prefix}{contact}_{quote(antenna, safe='')}.tdm"
        if path.exists():
            raise FileExistsError(path)
        paths[path] = content

    with ExitStack() as rollback:
        for path, content in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, mode="wb") as temp:
                temp.write(content.encode("utf-8"))
                temp.flush()
                os.link(temp.name, path)
                rollback.callback(path.unlink)
        rollback.pop_all()
    return tuple(paths)
