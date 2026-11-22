"""Sampled Cartesian orbits and reproducible comparisons in GCRF and RTN."""

from __future__ import annotations

import csv
import json
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import _native


def _frozen(values, shape):
    array = np.array(values, dtype=float, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite values with shape {shape}")
    array.setflags(write=False)
    return array


def _epochs(values):
    return tuple(_native.roundtrip_time(t) for t in values)


def _columns(values, axes, unit):
    return {f"{axis}_{unit}": values[:, i] for i, axis in enumerate(axes)}


class _Table:
    def to_csv(self, path):
        columns = self._columns()
        with Path(path).open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values(), strict=True))

    def to_polars(self):
        import polars as pl

        return pl.DataFrame(self._columns())


def _vector_statistics(values, epochs):
    norms = np.linalg.norm(values, axis=1)
    peak = int(np.argmax(norms))
    return dict(
        mean=values.mean(axis=0),
        rms=np.sqrt(np.mean(values**2, axis=0)),
        rms_3d=np.sqrt(np.mean(norms**2)),
        max_norm=norms[peak],
        max_epoch=epochs[peak],
    )


@dataclass(frozen=True, eq=False)
class EstimateDifferential(_Table):
    """Candidate minus reference, in GCRF and reference RTN."""

    epochs: tuple[str, ...]
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    position_rtn_m: np.ndarray
    velocity_rtn_m_s: np.ndarray
    interpolated: tuple[bool, ...]
    excluded_epochs: tuple[str, ...] = ()

    @classmethod
    def _compare(cls, epochs, candidate, reference, interpolated, excluded):
        delta = candidate - reference
        r, v = reference[:, :3], reference[:, 3:]
        normal = np.cross(r, v)
        radii = np.linalg.norm(r, axis=1, keepdims=True)
        norms = np.linalg.norm(normal, axis=1, keepdims=True)
        if np.any(radii == 0) or np.any(norms == 0):
            raise ValueError(
                "RTN requires nonzero reference radius and angular momentum"
            )
        radial, normal = r / radii, normal / norms
        basis = np.stack((radial, np.cross(normal, radial), normal), axis=1)
        dr, dv = delta[:, :3], delta[:, 3:]
        return cls(
            epochs,
            dr,
            dv,
            (basis @ dr[..., None])[..., 0],
            (basis @ dv[..., None])[..., 0],
            interpolated,
            excluded,
        )

    @property
    def position_norm_m(self):
        return np.linalg.norm(self.position_m, axis=1)

    @property
    def velocity_norm_m_s(self):
        return np.linalg.norm(self.velocity_m_s, axis=1)

    def statistics(self):
        return dict(
            count=len(self.epochs),
            position_m=_vector_statistics(self.position_m, self.epochs),
            velocity_m_s=_vector_statistics(self.velocity_m_s, self.epochs),
            position_rtn_m=_vector_statistics(self.position_rtn_m, self.epochs),
            velocity_rtn_m_s=_vector_statistics(self.velocity_rtn_m_s, self.epochs),
        )

    def _columns(self):
        return dict(
            epoch=self.epochs,
            sign=["candidate_minus_reference"] * len(self.epochs),
            reference_interpolated=self.interpolated,
            **_columns(self.position_m, "xyz", "m"),
            **_columns(self.velocity_m_s, "xyz", "m_s"),
            **_columns(self.position_rtn_m, "rtn", "m"),
            **_columns(self.velocity_rtn_m_s, "rtn", "m_s"),
            position_norm_m=self.position_norm_m,
            velocity_norm_m_s=self.velocity_norm_m_s,
        )


def _hermite(left, right, dt, u):
    p, v = left[:3], left[3:]
    q, w = right[:3], right[3:]
    # Local displacement avoids cancellation of the geocentric position in velocity.
    displacement = q - p
    a = 3 * displacement - dt * (2 * v + w)
    b = -2 * displacement + dt * (v + w)
    return np.r_[p + u * (dt * v + u * (a + u * b)), v + u * (2 * a + 3 * u * b) / dt]


@dataclass(frozen=True, eq=False)
class EstimateArc:
    """Strictly ordered GCRF orbital states, with independently timed SI covariances."""

    epochs: Sequence[str]
    states_si: np.ndarray
    covariances: Mapping[str, np.ndarray] = field(default_factory=dict)
    object_name: str | None = None
    object_id: str | None = None
    originator: str | None = None

    def __post_init__(self):
        times = _epochs(self.epochs)
        if not times or any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("arc epochs must be nonempty and strictly chronological")
        matrices = {}
        for label, matrix in self.covariances.items():
            epoch = _native.roundtrip_time(label)
            if epoch in matrices or not times[0] <= epoch <= times[-1]:
                raise ValueError("duplicate or out-of-coverage covariance epoch")
            matrix = _frozen(matrix, (6, 6))
            if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-15):
                raise ValueError("orbital covariance must be symmetric")
            matrices[epoch] = matrix
        object.__setattr__(self, "epochs", times)
        object.__setattr__(self, "states_si", _frozen(self.states_si, (len(times), 6)))
        object.__setattr__(self, "covariances", MappingProxyType(matrices))

    @classmethod
    def from_estimates(cls, estimates):
        points = tuple(estimates)
        return cls(
            [p.epoch for p in points],
            [p._parameters() for p in points],
            {
                p.epoch: p.orbital_marginal().covariance_si
                for p in points
                if p.covariance is not None
            },
        )

    @classmethod
    def from_smoothed(cls, steps):
        return cls.from_estimates(step.estimate for step in steps)

    @classmethod
    def from_oem(cls, path):
        from ._oem import read_oem

        return read_oem(path)

    def to_oem(self, *, object_name=None, object_id=None, originator=None):
        from ._exports import render_oem

        return render_oem(
            self.epochs,
            self.states_si,
            self.covariances,
            self.object_name if object_name is None else object_name,
            self.object_id if object_id is None else object_id,
            self.originator if originator is None else originator,
        )

    def write_oem(self, path, **metadata):
        Path(path).write_text(self.to_oem(**metadata), encoding="utf-8")

    def _state_at(self, epoch):
        i = bisect_left(self.epochs, epoch)
        if i < len(self.epochs) and self.epochs[i] == epoch:
            return self.states_si[i], False
        if i == 0 or i == len(self.epochs):
            raise ValueError(f"epoch outside arc coverage: {epoch}")
        dt = _native.elapsed(self.epochs[i - 1], self.epochs[i])
        u = _native.elapsed(self.epochs[i - 1], epoch) / dt
        return _hermite(self.states_si[i - 1], self.states_si[i], dt, u), True

    def at(self, epoch):
        from .api import StateEstimate

        epoch = _native.roundtrip_time(epoch)
        state, _ = self._state_at(epoch)
        return StateEstimate(
            epoch, state[:3], state[3:], covariance=self.covariances.get(epoch)
        )

    def __sub__(self, reference):
        if not isinstance(reference, EstimateArc):
            return NotImplemented
        return self.difference(reference)

    def difference(self, reference, *, align="exact"):
        if align == "exact":
            if self.epochs != reference.epochs:
                raise ValueError(
                    "epoch grids differ; use explicit reference_to_candidate alignment"
                )
            return EstimateDifferential._compare(
                self.epochs,
                self.states_si,
                reference.states_si,
                (False,) * len(self.epochs),
                (),
            )
        if align != "reference_to_candidate":
            raise ValueError("unknown arc alignment")
        indices = [
            i
            for i, t in enumerate(self.epochs)
            if reference.epochs[0] <= t <= reference.epochs[-1]
        ]
        if not indices:
            raise ValueError("arcs have no candidate samples within common coverage")
        times = tuple(self.epochs[i] for i in indices)
        excluded = self.epochs[: indices[0]] + self.epochs[indices[-1] + 1 :]
        rows, flags = zip(*(reference._state_at(t) for t in times), strict=True)
        return EstimateDifferential._compare(
            times, self.states_si[indices], np.asarray(rows), flags, excluded
        )

    def _fit_elements(self, at, product, catalog_id, designator):
        if at is None:
            duration = _native.elapsed(self.epochs[0], self.epochs[-1])
            at = min(
                self.epochs,
                key=lambda t: abs(_native.elapsed(self.epochs[0], t) - duration / 2),
            )
        return _native.arc_elements(
            self.states_si, self.epochs, at, product, catalog_id, designator
        )

    def to_tle(self, *, at=None, norad_catalog_id=None, international_designator=None):
        return tuple(
            self._fit_elements(
                at, "tle", norad_catalog_id, international_designator or self.object_id
            )
        )

    def to_omm(self, *, at=None, norad_catalog_id=None, international_designator=None):
        omm = json.loads(
            self._fit_elements(
                at, "omm", norad_catalog_id, international_designator or self.object_id
            )[0]
        )
        omm["EPOCH"] = omm["EPOCH"].removesuffix("Z")
        return omm
