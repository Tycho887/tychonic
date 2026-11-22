"""Verify independent synthetic RF and GNSS orbits across an OEM round trip."""

import argparse
from pathlib import Path
from uuid import UUID

import numpy as np
import satkit
import tychonic as tc
from tychonic import low_level as low

KEY = UUID(int=25)
FORCES = tc.ForceModel(use_space_weather=False)
CARRIER = 2.23e9


def rf_measurements(truth, times, rng):
    site = low.GroundStation(0, 0, 0)
    baseline = (59, 3, 0.2)
    antennas = low.Interferometer(baseline, CARRIER)
    sensors = [
        low.Observable.doppler(CARRIER),
        low.Observable.phase_difference(antennas),
        low.Observable.differential_doppler(antennas),
        low.Observable.azimuth_elevation(),
    ]
    sigma = np.array([0.5, 0.01, 0.7, 1e-4, 1e-4])
    covariance = np.diag(sigma**2)
    template = low.measurements.joint(
        times, site, sensors, np.zeros((len(times), 5)), covariance
    )
    propagation = low.PropagationConfig(
        times[0], settings=low.PropagationSettings(use_spaceweather=False)
    )
    x = np.r_[truth.position_m, truth.velocity_m_s]
    readings = (
        template.predict(x, propagation=propagation)
        + rng.normal(size=(len(times), 5)) * sigma
    )
    samples = tc.ContactSamples(
        UUID(int=1),
        tc.GroundStation("site", 0, 0, 0),
        [t.to_rfc3339() for t in times],
        carrier_hz=CARRIER,
    )
    job = tc.TrackingData(KEY)
    job.add_joint(
        tc.ObservationBatch(
            samples=samples,
            covariance=covariance,
            doppler_hz=readings[:, 0],
            phase_difference_rad=readings[:, 1],
            differential_doppler_hz=readings[:, 2],
            azimuth_rad=readings[:, 3],
            elevation_rad=readings[:, 4],
            phase_baseline_enu_m=baseline,
            differential_baseline_enu_m=baseline,
        )
    )
    return job


def run(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(25)
    start = satkit.time.from_rfc3339("2024-01-01T12:00:00Z")
    r, v = satkit.frametransform.itrf_to_gcrf_state(
        np.array([6780000.0, 50000.0, 0.0]), np.array([0.0, 7100.0, 1000.0]), start
    )
    truth = tc.StateEstimate(start.to_rfc3339(), r, v)
    seed = tc.StateEstimate(
        truth.epoch,
        r + [30, -20, 15],
        v + [0.1, -0.2, 0.15],
        covariance=np.diag([100.0**2] * 3 + [1.0] * 3),
    )
    times = [start + satkit.duration.from_seconds(s) for s in range(0, 241, 4)]
    epochs = [t.to_rfc3339() for t in times]
    exact = truth.to_arc(epochs, force_model=FORCES)
    sigma = np.array([3.0] * 3 + [0.03] * 3)
    nav = exact.states_si[::4] + rng.normal(size=exact.states_si[::4].shape) * sigma
    fixes = tc.GnssFixBatch(
        spacecraft_id=KEY,
        epochs=epochs[::4],
        fix_ids=[f"gps-{i}" for i in range(len(nav))],
        frame="GCRF",
        position_m=nav[:, :3],
        velocity_m_s=nav[:, 3:],
        covariance=np.diag(sigma**2),
    )
    profile = tc.CalibratedLM(gradient_tolerance=1e-5, cost_tolerance=1e-9)

    def fit(data, profile):
        return (
            tc.ODProblem(data, initial_guess=seed, force_model=FORCES, profile=profile)
            .solve()
            .estimate.to_arc(epochs, force_model=FORCES)
        )

    rf = fit(rf_measurements(truth, times[::2], rng), profile)
    batch = fit(fixes, tc.CalibratedLM())
    ekf = tc.EnsembleFilter.ekf(
        force_model=FORCES,
        estimate_doppler_bias=False,
        retain_history=True,
        noise=tc.OrbitProcessNoise(acceleration_psd_m2_s3=1e-8),
    )
    ekf.add_spacecraft(KEY, seed)
    updates = ekf.update_gnss(fixes)
    smoothed = tc.EstimateArc.from_smoothed(ekf.smooth(KEY))
    held = tc.EstimateArc(epochs[1::2], exact.states_si[1::2])
    loaded = {}
    for name, arc in (("rf", rf), ("gnss-batch", batch), ("gnss-rts", smoothed)):
        path = directory / f"{name}.oem"
        arc.write_oem(
            path,
            object_name="Synthetic LEO",
            object_id="2024-001A",
            originator="Tychonic",
        )
        loaded[name] = tc.EstimateArc.from_oem(path)
        # Candidate samples are evaluated at the held-out epochs for this check.
        validation = (
            tc.EstimateArc.from_estimates(loaded[name].at(t) for t in held.epochs)
            - held
        )
        rms = validation.statistics()["position_m"]["rms_3d"]
        print(f"{name} held-out position RMS {rms:.3f} m")
    original = rf.difference(smoothed, align="reference_to_candidate")
    reproduced = loaded["rf"].difference(
        loaded["gnss-rts"], align="reference_to_candidate"
    )
    np.testing.assert_allclose(
        original.position_m, reproduced.position_m, atol=2e-9, rtol=0
    )
    np.testing.assert_allclose(
        original.statistics()["position_m"]["rms"],
        reproduced.statistics()["position_m"]["rms"],
        atol=2e-9,
        rtol=0,
    )
    reproduced.to_csv(directory / "rf-minus-gnss.csv")
    residuals = fixes.residuals_against(loaded["gnss-rts"], updates=updates)
    np.testing.assert_allclose(
        residuals.residuals_si,
        fixes.residuals_against(smoothed).residuals_si,
        atol=2e-9,
        rtol=0,
    )
    residuals.to_csv(directory / "gnss-fix-residuals.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
