"""Spacecraft receiver navigation fixes and signed measurement residuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

import numpy as np

from . import _native
from .verification import _columns, _epochs, _frozen, _Table, _vector_statistics


@dataclass(frozen=True)
class GnssReadingRef:
    spacecraft_id: UUID
    observation_id: str
    epoch: str


@dataclass(frozen=True, eq=False, kw_only=True)
class GnssFixBatch:
    """Receiver fixes in SI units. Covariance order is xyz then optional vx,vy,vz."""

    spacecraft_id: UUID
    epochs: Sequence[str]
    fix_ids: Sequence[str]
    position_m: np.ndarray
    covariance: np.ndarray
    frame: Literal["GCRF", "ITRF"]
    velocity_m_s: np.ndarray | None = None
    _native_batch: object = field(init=False, repr=False)

    def __post_init__(self):
        epochs, ids = _epochs(self.epochs), tuple(self.fix_ids)
        n = len(epochs)
        if not n or len(ids) != n or len(set(ids)) != n:
            raise ValueError("supply a unique fix ID per GNSS row")
        if not all(isinstance(key, str) and key for key in ids):
            raise ValueError("fix IDs must be nonempty strings")
        position = _frozen(self.position_m, (n, 3))
        values = position
        if self.velocity_m_s is not None:
            velocity = _frozen(self.velocity_m_s, (n, 3))
            object.__setattr__(self, "velocity_m_s", velocity)
            values = np.column_stack((position, velocity))
        m = values.shape[1]
        p = np.asarray(self.covariance)
        if p.shape not in ((m, m), (n, m, m)):
            raise ValueError("expected shared or per-fix covariance")
        p = _frozen(p, p.shape)
        native = _native.NativeGnssBatch(
            epochs, self.frame, values, np.broadcast_to(p, (n, m, m))
        )
        object.__setattr__(self, "epochs", epochs)
        object.__setattr__(self, "fix_ids", ids)
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "covariance", p)
        object.__setattr__(self, "_native_batch", native)

    @classmethod
    def from_gps_week_seconds(cls, weeks, seconds_of_week, **fields):
        epochs = [
            _native.gps_epoch(w, s) for w, s in zip(weeks, seconds_of_week, strict=True)
        ]
        return cls(epochs=epochs, **fields)

    def residuals_against(self, arc, *, updates=()):
        """Observed minus arc in GCRF. Optionally join forward filter diagnostics."""
        values = np.asarray(self._native_batch.values_gcrf())
        model, interpolated = zip(*(arc._state_at(t) for t in self.epochs), strict=True)
        residual = values - np.asarray(model)[:, : values.shape[1]]
        refs = tuple(
            GnssReadingRef(self.spacecraft_id, key, t)
            for key, t in zip(self.fix_ids, self.epochs, strict=True)
        )
        diagnostics = {event.reading: event for event in updates}
        if diagnostics.keys() - set(refs):
            raise ValueError("update does not belong to this GNSS batch")
        return GnssResiduals(
            refs, residual, interpolated, tuple(diagnostics.get(ref) for ref in refs)
        )


@dataclass(frozen=True, eq=False)
class GnssResiduals(_Table):
    readings: tuple[GnssReadingRef, ...]
    residuals_si: np.ndarray
    interpolated: tuple[bool, ...]
    updates: tuple

    def statistics(self):
        epochs = tuple(r.epoch for r in self.readings)
        result = dict(
            count=len(epochs),
            position_m=_vector_statistics(self.residuals_si[:, :3], epochs),
        )
        if self.residuals_si.shape[1] == 6:
            result["velocity_m_s"] = _vector_statistics(
                self.residuals_si[:, 3:], epochs
            )
        return result

    def _columns(self):
        n, m = self.residuals_si.shape
        columns = dict(
            epoch=[r.epoch for r in self.readings],
            spacecraft_id=[str(r.spacecraft_id) for r in self.readings],
            fix_id=[r.observation_id for r in self.readings],
            sign=["observed_minus_estimated"] * n,
            interpolated=self.interpolated,
            **_columns(self.residuals_si[:, :3], "xyz", "m"),
        )
        if m == 6:
            columns.update(_columns(self.residuals_si[:, 3:], "xyz", "m_s"))
        if any(self.updates):
            columns.update(self._diagnostics(m))
        return columns

    def _diagnostics(self, m):
        columns = {}
        columns["accepted"] = [u.accepted if u else None for u in self.updates]
        columns["nis"] = [
            u.normalized_innovation_squared if u else None for u in self.updates
        ]
        for j, axis in enumerate(("x_m", "y_m", "z_m", "x_m_s", "y_m_s", "z_m_s")[:m]):
            columns[f"innovation_{axis}"] = [
                u.innovation[j] if u else None for u in self.updates
            ]
        return columns
