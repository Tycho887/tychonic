"""Paired orbit fits and common physical scores on frozen GMAT references."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from functools import cached_property
from time import monotonic
from uuid import UUID

import numpy as np
import satkit
import tychonic as tc
from tychonic import _native

from .reference import (
    CARRIER,
    CASES,
    FIXTURES,
    FOV,
    LIGHT_SPEED,
    SIGMAS,
    STATIONS,
    load,
)

OFFSET = np.array([300, -400, 200, 0.15, -0.10, 0.20])
SCALES = np.array([100, 100, 100, 0.1, 0.1, 0.1, 0.01])
METHODS = ("calibrated", "constrained", "projected_lm", "projected_constrained")
PAIRS = {"public": METHODS[:2], "parity": METHODS[2:]}
ENDPOINTS = {"delivery": 0, "1h": 60, "24h": 61}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def direction(angles):
    az, el = angles.T
    return np.column_stack(
        [np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
    )


def coordinates(delta, truth):
    r, v = truth.reshape(2, 3)
    radial = r / norm(r)
    normal = np.cross(r, v)
    normal /= norm(normal)
    rtn = np.stack([radial, np.cross(normal, radial), normal])
    return dict(
        pos_m=norm(delta[:3]),
        vel_m_s=norm(delta[3:]),
        rtn_m=(rtn @ delta[:3]).tolist(),
        rtn_m_s=(rtn @ delta[3:]).tolist(),
    )


def scores(trajectory, reference, truth):
    delta = trajectory - reference
    return dict(
        endpoints={k: coordinates(delta[i], truth[i]) for k, i in ENDPOINTS.items()},
        hour_rmse_m=rms(norm(delta[1:61, :3])),
    )


def near_three(indices, slant):
    if len(indices) <= 3:
        return indices
    center = np.argmin(slant)
    before = min(max(1, 2 - (len(indices) - center - 1)), center)
    keep = [center]
    for edge, count in [(0, before), (len(indices) - 1, 2 - before)]:
        for j in range(1, count + 1):
            target = (
                indices[center] + (indices[edge] - indices[center]) * 0.5 * j / count
            )
            choices = [
                i
                for i in range(min(center, edge), max(center, edge) + 1)
                if i not in keep
            ]
            keep.append(min(choices, key=lambda i: abs(indices[i] - target)))
    return indices[keep]


class Case:
    def __init__(self, name):
        self.name = name
        self.case = CASES[name]
        self.fixture = load(name)
        self.rows = self.fixture["observations"]
        self.epoch = self.case["epoch"]
        start = datetime.fromisoformat(self.epoch)
        minutes, sites, contacts = self.rows[:, :3].astype(int).T
        self.minutes = minutes
        self.times = [(start + timedelta(minutes=int(m))).isoformat() for m in minutes]
        self.sites = [STATIONS[i][1:] for i in sites]
        self.contacts = contacts
        self.groups = [np.flatnonzero(contacts == i) for i in np.unique(contacts)]
        self.forecast_epochs = [
            (start + timedelta(minutes=int(m))).isoformat()
            for m in self.fixture["minutes"]
        ]
        provenance = json.loads((FIXTURES / "provenance.json").read_text())[name]
        # A 1,000 km margin exceeds a full minute at 16 km/s on these coasts.
        self.fit_drag = name == "leo"
        self.forces = tc.ForceModel(
            regime=name,
            arc_min_altitude_m=(
                None
                if self.fit_drag
                else provenance["minimum_sampled_altitude_m"] - 1e6
            ),
            gravity_model="JGM3",
            fixed_drag_m2_kg=self.case["drag"],
            use_space_weather=False,
        )
        # NativeBatch shares one propagation across all stations for diagnostics.
        self.model = _native.NativeBatch(
            self.times,
            self.sites,
            json.dumps(
                [
                    {"kind": "doppler", "carrier_hz": CARRIER},
                    {"kind": "azimuth_elevation"},
                ]
            ),
            self.rows[:, 3:],
            np.tile(np.diag(SIGMAS**2), (len(minutes), 1, 1)),
        )
        self.seed = self.estimate(
            self.fixture["initial"] + OFFSET,
            self.case["drag"] if self.fit_drag else None,
        )

    def estimate(self, state, drag):
        return tc.StateEstimate(self.epoch, state[:3], state[3:], drag_m2_kg=drag)

    def predictions(self, estimate):
        forces = self.forces
        if estimate.drag_m2_kg is not None:
            forces = replace(forces, fixed_drag_m2_kg=estimate.drag_m2_kg)
        return np.array(
            self.model.predict(
                forces._config(self.epoch),
                np.r_[estimate.position_m, estimate.velocity_m_s].tolist(),
            )
        )

    def arc(self, estimate):
        # The measurement-only comparison needs the Cartesian point trajectory.
        return (
            replace(estimate, covariance=None)
            .to_arc(self.forecast_epochs, force_model=self.forces)
            .states_si
        )

    @cached_property
    def selected(self):
        unique, inverse = np.unique(self.times, return_inverse=True)
        positions = self.seed.to_arc(
            unique.tolist(), force_model=self.forces
        ).states_si[:, :3]
        mask = np.zeros(len(self.rows), dtype=bool)
        for group in self.groups:
            i = group[0]
            site = satkit.itrfcoord(
                latitude_deg=self.sites[i][0],
                longitude_deg=self.sites[i][1],
                altitude=self.sites[i][2],
            )
            stations = [
                satkit.frametransform.qitrf2gcrf_approx(
                    satkit.time.from_rfc3339(self.times[k])
                )
                * site.vector
                for k in group
            ]
            slant = norm(positions[inverse[group]] - stations)
            mask[group[near_three(np.arange(len(group)), slant)]] = True
        return mask

    def measurements(self, trial):
        seed = 2026112500 + list(CASES).index(self.name) * 100 + trial
        data = self.rows[:, 3:].copy()
        if trial:
            data += (
                np.random.Generator(np.random.PCG64(seed)).normal(size=data.shape)
                * SIGMAS
            )
        return data, seed

    def tracking(self, data, joint):
        tracking = tc.TrackingData(UUID(int=1))
        for group in self.groups:
            i = group[0]
            station = tc.GroundStation(*STATIONS[int(self.rows[i, 1])])
            samples = tc.ContactSamples(
                UUID(int=int(self.contacts[i]) + 1),
                station,
                [self.times[k] for k in group],
                CARRIER,
            )
            if joint:
                tracking.add_joint(
                    tc.ObservationBatch(
                        samples=samples,
                        doppler_hz=data[group, 0],
                        azimuth_rad=data[group, 1],
                        elevation_rad=data[group, 2],
                        covariance=np.diag(SIGMAS**2),
                    )
                )
            else:
                tracking.add_doppler(samples, data[group, 0], sigma_hz=SIGMAS[0])
        return tracking

    def fit(self, method, data, tight=False):
        fit_drag = self.fit_drag
        if method == "calibrated":
            profile = tc.CalibratedLM(fit_drag=fit_drag)
        elif method == "projected_lm":
            options = (
                dict(gradient_tolerance=1e-9, step_tolerance=1e-13, cost_tolerance=1e-9)
                if tight
                else {}
            )
            profile = tc.ContactBiasFit(fit_drag=fit_drag, **options)
        elif tight:
            return self.tight_constrained(data)
        else:
            profile = tc.ConstrainedFit(full_fov_rad=FOV)
        job = tc.ODProblem(
            self.tracking(data, method in PAIRS["public"]),
            initial_guess=self.seed,
            force_model=self.forces,
            profile=profile,
        )
        return job.solve()

    def tight_constrained(self, data):
        # The public profile uses FitOptions::default(). Only this control changes tol.
        rates = [
            (
                str(UUID(int=int(c) + 1)),
                t,
                site,
                -hz * LIGHT_SPEED / CARRIER,
                SIGMAS[0] * LIGHT_SPEED / CARRIER,
            )
            for c, t, site, hz in zip(
                self.contacts, self.times, self.sites, data[:, 0], strict=True
            )
        ]
        x, _, biases, rss, it, epoch, excess, _, _ = _native.contacts(
            self.forces._config(self.epoch, self.fit_drag),
            self.seed._parameters(self.fit_drag),
            rates,
            [],
            [1.0, 1.0],
            fov=FOV,
            solver_tolerance=1e-7,
        )
        return tc.FitResult(
            estimate=self.estimate(np.asarray(x[:6]), x[6] if self.fit_drag else None),
            last_contributing_epoch=epoch,
            used_weighted_prior=False,
            whitened_rss=rss,
            iterations=it,
            max_pointing_violation_rad=excess,
            contact_bias_hz={UUID(k): -v * CARRIER / LIGHT_SPEED for k, v in biases},
        )

    def baseline(self):
        truth_seed = self.estimate(self.fixture["initial"], self.seed.drag_m2_kg)
        predicted = self.predictions(truth_seed)
        residual = predicted - self.rows[:, 3:]
        residual[:, 1] = (residual[:, 1] + np.pi) % (2 * np.pi) - np.pi
        result = scores(
            self.arc(truth_seed), self.fixture["truth"], self.fixture["truth"]
        )
        result.update(
            doppler_rms_hz=rms(residual[:, 0]),
            az_rms_deg=rms(np.rad2deg(residual[:, 1])),
            el_rms_deg=rms(np.rad2deg(residual[:, 2])),
        )
        columns = []
        seed = self.seed._parameters(self.fit_drag)
        for offset in np.diag(SCALES[: len(seed)]):

            def shifted(sign):
                x = seed + sign * offset
                estimate = self.estimate(x[:6], x[6] if self.fit_drag else None)
                return self.project(self.predictions(estimate)[:, 0])

            columns.append((shifted(1) - shifted(-1)) / (2 * SIGMAS[0]))
        matrix = np.column_stack(columns)
        result.update(
            projected_singular_values=np.linalg.svd(matrix, compute_uv=False).tolist(),
            rank_at_seed=int(np.linalg.matrix_rank(matrix)),
            orbit_columns=len(seed),
            drag_001_rms_sigma=rms(matrix[:, -1]) if self.fit_drag else None,
        )
        return result

    def project(self, values):
        means = np.bincount(self.contacts, weights=values) / np.bincount(self.contacts)
        return values - means[self.contacts]

    def diagnostics(self, fit, data, method):
        estimate = fit.estimate
        predicted = self.predictions(estimate)
        raw = predicted[:, 0] - data[:, 0]
        correction = [
            fit.contact_bias_hz.get(UUID(int=int(c) + 1), 0.0) for c in self.contacts
        ]
        output = dict(
            doppler_rms_hz=rms(raw + correction),
            raw_doppler_rms_hz=rms(raw),
            projected_rss=float(np.sum((self.project(raw) / SIGMAS[0]) ** 2)),
        )
        if method != "calibrated":
            # Independent state-only repropagation may differ from the seven-state
            # STM integration and each solver's force-term interpolation cache.
            output["rss_replay_delta"] = output["projected_rss"] - fit.whitened_rss
        if method == "constrained":
            measured, model = direction(data[:, 1:]), direction(predicted[:, 1:])
            offsets = np.arctan2(
                norm(np.cross(measured, model)), (measured * model).sum(axis=1)
            )
            excess = np.maximum(offsets - FOV / 2, 0)
            output.update(
                selected_excess_rad=fit.max_pointing_violation_rad,
                selected_replay_excess_rad=float(max(excess[self.selected], default=0)),
                omitted_excess_rad=float(max(excess[~self.selected], default=0)),
            )
        return output


def attempt(case, method, data, tight=False):
    start = monotonic()
    try:
        fit = case.fit(method, data, tight)
    except (tc.FitError, _native.TychonicError) as exc:
        return dict(status="failed", error=str(exc), seconds=monotonic() - start), None
    seconds = monotonic() - start
    last = datetime.fromisoformat(fit.last_contributing_epoch)
    if last != datetime.fromisoformat(case.forecast_epochs[0]):
        raise ValueError(f"fit cutoff {last} differs from scheduled delivery")
    arc = case.arc(fit.estimate)
    truth = case.fixture["truth"]
    output = scores(arc, truth, truth)
    output.update(case.diagnostics(fit, data, method))
    output.update(
        status="ok",
        seconds=seconds,
        rss=fit.whitened_rss,
        iterations=fit.iterations,
        rank=fit.rank,
        drag=fit.estimate.drag_m2_kg,
        initial_epoch_state=np.r_[
            fit.estimate.position_m, fit.estimate.velocity_m_s
        ].tolist(),
        biases_hz={str(k): v for k, v in fit.contact_bias_hz.items()},
    )
    return output, arc
