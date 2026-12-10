"""Serial, bounded fit execution with atomic, input-keyed checkpoints."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np

from .reference import HERE, digest
from .study import METHODS, PAIRS, scores
from .worker import MEMORY_MIB, TIMEOUT_S


def checkpoint_directory(root, environment):
    from tychonic import _native, _profiles, api

    files = [
        HERE / name for name in ("study.py", "reference.py", "worker.py", "replay.py")
    ]
    identity = dict(
        source=[
            digest(p) for p in [*files, Path(api.__file__), Path(_profiles.__file__)]
        ],
        native=digest(Path(_native.__file__)),
        environment=environment,
    )
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    directory = root / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def limited(reason, elapsed):
    return dict(
        result=dict(status="resource_limited", error=reason, seconds=elapsed), arc=None
    )


def execute(name, trial, method, mode):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
        SATKIT_OFFLINE="1",
    )
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "result.json"
        args = [
            sys.executable,
            "-m",
            "benchmarks.gmat.worker",
            name,
            str(trial),
            method,
            mode,
            str(output),
        ]
        start = monotonic()
        try:
            done = subprocess.run(
                args,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return limited(f"{TIMEOUT_S} s worker time limit", monotonic() - start)
        if not done.returncode:
            return json.loads(output.read_text())
        if any(
            msg in done.stdout
            for msg in ("memory allocation", "MemoryError", "Cannot allocate memory")
        ):
            return limited(f"{MEMORY_MIB} MiB address-space limit", monotonic() - start)
        raise RuntimeError(f"{name}/{trial}/{method}/{mode}: {done.stdout[-3000:]}")


def cached_fit(directory, name, trial, method, mode="ordinary"):
    key = f"{name}-{trial}-{method}-{mode}"
    path = directory / (key + ".json")
    if path.exists():
        return json.loads(path.read_text())
    entry = execute(name, trial, method, mode)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
        json.dump(entry, tmp, allow_nan=False)
    os.replace(tmp.name, path)
    result = entry["result"]
    print(
        key,
        result.get("status", "measured"),
        f"{result.get('seconds', 0):.1f}s",
        flush=True,
    )
    return entry


def compare(a, b, truth):
    if a["arc"] is None or b["arc"] is None:
        return None
    return scores(np.asarray(a["arc"]), np.asarray(b["arc"]), truth)


def trial_record(directory, case, trial):
    name = case.name
    data, seed = case.measurements(trial)
    truth = case.fixture["truth"]
    entries = {m: cached_fit(directory, name, trial, m) for m in METHODS}
    pairs = {}
    for pair, (a, b) in PAIRS.items():
        difference = compare(entries[a], entries[b], truth)
        if difference is not None:
            pairs[pair] = difference
    record = dict(
        case=name,
        trial=trial,
        noise_seed=seed,
        input_sha256=hashlib.sha256(data.astype("<f8").tobytes()).hexdigest(),
        fits={m: e["result"] for m, e in entries.items()},
        pairs=pairs,
    )
    if trial == 0:
        record["baseline"] = cached_fit(directory, name, 0, "baseline")["result"]
        if "endpoints" not in record["baseline"]:
            raise RuntimeError(
                f"{name} propagation baseline failed: {record['baseline']}"
            )
        record["tight"] = tighter_controls(directory, case, entries)
    return record


def tighter_controls(directory, case, entries):
    results = {}
    for method in PAIRS["parity"]:
        entry = cached_fit(directory, case.name, 0, method, "tight")
        result = entry["result"]
        difference = compare(entry, entries[method], case.fixture["truth"])
        if difference is not None:
            result["change"] = difference
            result["rss_change"] = result["rss"] - entries[method]["result"]["rss"]
        results[method] = result
    return results
