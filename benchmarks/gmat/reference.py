"""Generate independent simultaneous geometric observations from GMAT states."""

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from string import Template

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
CONFIG = json.loads((HERE / "cases.json").read_text())
CASES = CONFIG["cases"]
STATIONS = CONFIG["stations"]
CARRIER = 2.23e9
LIGHT_SPEED = 299792458.0
SIGMAS = np.array([1.0, np.deg2rad(0.01), np.deg2rad(0.01)])
FOV = np.deg2rad(0.1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def script(case, report):
    if "elements" in case:
        kind = "Keplerian"
        keys = "SMA ECC INC RAAN AOP TA"
        values = case["elements"]
    else:
        kind = "Cartesian"
        keys = "X Y Z VX VY VZ"
        values = case["cartesian_icrf_km"]
    initial = [f"Sat.DisplayStateType = {kind};"]
    initial.extend(f"Sat.{k} = {v};" for k, v in zip(keys.split(), values, strict=True))
    cols = [
        f"Sat.{frame}.{axis}"
        for frame in ("Inertial", "EarthFixed")
        for axis in "X Y Z VX VY VZ".split()
    ]
    drag = "Forces.Drag = None;"
    if case["drag"]:
        drag = """Forces.Drag.AtmosphereModel = MSISE90;
Forces.Drag.HistoricWeatherSource = 'ConstantFluxAndGeoMag';
Forces.Drag.F107 = 150;
Forces.Drag.F107A = 150;
Forces.Drag.MagneticIndex = 4;"""
    return Template((HERE / "coast.script.in").read_text()).substitute(
        epoch=datetime.fromisoformat(case["epoch"]).strftime("%d %b %Y %H:%M:%S.%f")[
            :-3
        ],
        initial="\n".join(initial),
        report=report,
        drag=drag,
        minutes=(case["hours"] + 24) * 60,
        columns="Sat.UTCModJulian " + " ".join(cols),
    )


def generate_grid(case, gmat, work):
    report = work / "states.txt"
    mission = work / "coast.script"
    mission.write_text(script(case, report))
    startup = (gmat / "bin/gmat_startup_file.txt").read_text()
    startup = re.sub(r"(?m)^OUTPUT_PATH\s*=.*$", f"OUTPUT_PATH = {work}/", startup)
    startup = re.sub(r"(=\s*)\.\./", lambda m: m[1] + str(gmat) + "/", startup)
    startup = re.sub(r"(?m)^PLUGIN\s*=.*libMatlabInterface.*$", "", startup)
    (work / "startup.txt").write_text(startup)
    run = subprocess.run(
        [gmat / "bin/GmatConsole", "-s", work / "startup.txt", "-r", mission],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
    )
    if run.returncode or "Mission run completed." not in run.stdout:
        raise RuntimeError((run.stdout + run.stderr)[-5000:])
    grid = np.loadtxt(report)
    count = 1 + (case["hours"] + 24) * 60
    # GMAT ModJulian day zero is JD 2430000.0. Unix epoch is JD 2440587.5.
    elapsed = (grid[:, 0] - 10587.5) * 86400 - datetime.fromisoformat(
        case["epoch"]
    ).timestamp()
    np.testing.assert_allclose(elapsed, np.arange(count) * 60, atol=3e-5, rtol=0)
    if grid.shape != (count, 13) or not np.isfinite(grid).all():
        raise ValueError("incomplete GMAT state report")
    states = grid[:, 1:] * 1000
    np.testing.assert_allclose(
        np.linalg.norm(states[:, :3], axis=1),
        np.linalg.norm(states[:, 6:9], axis=1),
        atol=1e-5,
        rtol=1e-13,
    )
    return states


def topocentric(fixed_si, station):
    _, lat, lon, alt = station
    lat, lon = np.deg2rad([lat, lon])
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    north = np.cross(up, east)
    e2 = 1 - (1 - 1 / 298.257223563) ** 2
    radius = 6378137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    site = (radius * np.array([1, 1, 1 - e2]) + alt) * up
    delta = fixed_si[:, :3] - site
    slant = np.linalg.norm(delta, axis=1)
    rate = np.sum(delta * fixed_si[:, 3:], axis=1) / slant
    enu = delta @ np.stack([east, north, up]).T
    az = np.arctan2(enu[:, 0], enu[:, 1]) % (2 * np.pi)
    el = np.arctan2(enu[:, 2], np.hypot(enu[:, 0], enu[:, 1]))
    return slant, np.column_stack([-CARRIER / LIGHT_SPEED * rate, az, el])


def observations(states, case):
    rows = []
    contact = 0
    for site, station in enumerate(STATIONS):
        slant, obs = topocentric(states[:, 6:], station)
        # Check Doppler sign and scale with a central range difference. Avoid extrema.
        fd = (slant[:-4] - 8 * slant[1:-3] + 8 * slant[3:-1] - slant[4:]) / 720
        rr = -LIGHT_SPEED / CARRIER * obs[2:-2, 0]
        strong = np.abs(rr) > 0.7 * np.max(np.abs(rr))
        np.testing.assert_allclose(fd[strong], rr[strong], rtol=0.06, atol=0.03)
        visible = np.flatnonzero(obs[: case["hours"] * 60 + 1, 2] > np.deg2rad(10))
        for arc in np.split(visible, np.flatnonzero(np.diff(visible) != 1) + 1):
            sample = arc[:: case["cadence_min"]]
            if len(sample) < 3:
                continue
            rows.extend([m, site, contact, *obs[m]] for m in sample)
            contact += 1
    return np.asarray(rows)


def score_minutes(last):
    return np.r_[last, last + np.arange(1, 61), last + 1440]


def check_orientation(case, states):
    import satkit

    start = datetime.fromisoformat(case["epoch"])
    # Independent check of the GMAT EarthFixed -> geocentric ICRF orientation.
    # Satkit uses IAU 2006/2000A and GMAT EarthFixed uses a different reduction.
    angles = []
    for minute in (0, len(states) // 2, len(states) - 1):
        t = satkit.time.from_datetime(start + timedelta(minutes=minute))
        fixed = states[minute, 6:9]
        measured = states[minute, :3]
        rotated = satkit.frametransform.qitrf2gcrf(t) * fixed
        angles.append(
            np.arctan2(np.linalg.norm(np.cross(measured, rotated)), measured @ rotated)
        )
    maximum = float(np.rad2deg(max(angles)) * 3600)
    if maximum > 1:
        raise ValueError(f"GMAT inertial/fixed orientation differs by {maximum} arcsec")
    return maximum


def convention_hash(name):
    settings = dict(
        case=CASES[name],
        stations=STATIONS,
        carrier_hz=CARRIER,
        min_elevation_deg=10,
        minimum_samples=3,
    )
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def gmat_sources(gmat):
    files = [
        "bin/GmatConsole-R2025a",
        "bin/libGmatBase.so.R2025a",
        "data/gravity/earth/JGM3.cof",
        "data/planetary_coeff/eopc04_08.62-now",
        "data/icrf/ICRF_Table.txt",
        "data/time/tai-utc.dat",
        "data/planetary_ephem/de/leDE1941.405",
    ]
    return {f: digest(gmat / f) for f in files}


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def generate(gmat, names, destination=FIXTURES):
    destination.mkdir(parents=True, exist_ok=True)
    gmat = gmat.resolve()
    inputs = gmat_sources(gmat)
    hashes = read_json(destination / "hashes.json")
    provenance = read_json(destination / "provenance.json")
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp).resolve()
        for name in names:
            case = CASES[name]
            with tempfile.TemporaryDirectory() as work:
                states = generate_grid(case, gmat, Path(work))
            orientation = check_orientation(case, states)
            rows = observations(states, case)
            minutes = score_minutes(int(rows[:, 0].max()))
            path = staging / f"{name}.npz"
            np.savez_compressed(
                path,
                initial=states[0, :6],
                observations=rows,
                minutes=minutes,
                truth=states[minutes, :6],
            )
            hashes[name] = digest(path)
            provenance[name] = dict(
                gmat_release="R2025a",
                gmat_files=inputs,
                conventions_sha256=convention_hash(name),
                script_sha256=hashlib.sha256(
                    script(case, "states.txt").encode()
                ).hexdigest(),
                orientation_max_arcsec=orientation,
                minimum_sampled_altitude_m=float(
                    np.linalg.norm(states[:, :3], axis=1).min() - 6378137
                ),
                maximum_sampled_speed_m_s=float(
                    np.linalg.norm(states[:, 3:6], axis=1).max()
                ),
            )
            print(name, len(rows), int(rows[:, 2].max()) + 1, flush=True)
        for filename, obj in (("hashes.json", hashes), ("provenance.json", provenance)):
            (staging / filename).write_text(
                json.dumps(obj, indent=2, sort_keys=True) + "\n"
            )
        for name in names:
            os.replace(staging / f"{name}.npz", destination / f"{name}.npz")
        for filename in ("provenance.json", "hashes.json"):
            os.replace(staging / filename, destination / filename)


def load(name, directory=FIXTURES):
    data = (directory / f"{name}.npz").read_bytes()
    hashes = read_json(directory / "hashes.json")
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"{name} fixture checksum mismatch")
    if read_json(directory / "provenance.json")[name][
        "conventions_sha256"
    ] != convention_hash(name):
        raise ValueError(f"{name} fixture and case settings differ")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return dict(archive)
