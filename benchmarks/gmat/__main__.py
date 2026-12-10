"""Run with python -m benchmarks.gmat from the repository root."""

import argparse
import gzip
import json
import os
import platform
import tempfile
from dataclasses import asdict
from pathlib import Path

from .reference import CASES, FIXTURES, HERE, STATIONS, digest, generate, load

RESULTS = HERE / "results.json.gz"
REPORT = HERE.parents[1] / "docs/gmat-validation.md"


def schedule(name):
    rows = load(name)["observations"]
    return dict(
        rows=len(rows),
        contacts=len(set(rows[:, 2])),
        stations=[STATIONS[i][0] for i in sorted(set(rows[:, 1].astype(int)))],
        span_h=float(rows[:, 0].max() - rows[:, 0].min()) / 60,
        cadence_min=CASES[name]["cadence_min"],
    )


def environment(names):
    import numpy
    import satkit
    import tychonic

    data = Path(os.environ["SATKIT_DATA"])
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "satkit": satkit.__version__,
        "tychonic_python": tychonic.__version__,
        "tychonic_rust": tychonic.__core_version__,
        "satkit_data": {
            f: digest(data / f) for f in ("linux_p1550p2650.440", "finals2000A.all")
        },
        "fixtures": {n: digest(FIXTURES / f"{n}.npz") for n in names},
        "provenance_sha256": digest(FIXTURES / "provenance.json"),
        "schedules": {n: schedule(n) for n in names},
        "cases_sha256": digest(HERE / "cases.json"),
    }


def run(args):
    from .replay import checkpoint_directory, trial_record
    from .study import Case
    from .worker import MEMORY_MIB, TIMEOUT_S

    metadata = environment(args.cases)
    metadata["worker_limits"] = dict(
        cpu_cores=1,
        concurrent_fits=1,
        address_space_mib=MEMORY_MIB,
        wall_seconds=TIMEOUT_S,
    )
    directory = checkpoint_directory(args.checkpoints, metadata)
    cases = [Case(name) for name in args.cases]
    records = [
        trial_record(directory, case, t)
        for t in range(args.trials + 1)
        for case in cases
    ]
    records.sort(key=lambda r: (list(CASES).index(r["case"]), r["trial"]))
    payload = dict(
        environment=metadata,
        checkpoint_fingerprint=directory.name,
        force_models={case.name: asdict(case.forces) for case in cases},
        trials=args.trials,
        cases=args.cases,
        records=records,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        tmp.write(
            gzip.compress(
                json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(),
                mtime=0,
            )
        )
    os.replace(tmp.name, args.output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="regenerate frozen GMAT references")
    gen.add_argument("--output-dir", type=Path, default=FIXTURES)
    gen.add_argument("--gmat-root", type=Path, required=True)
    run_cli = commands.add_parser("run", help="fit and score replay trials")
    for cmd in (gen, run_cli):
        cmd.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    run_cli.add_argument(
        "--checkpoints", type=Path, default=Path("artifacts/gmat/checkpoints")
    )
    run_cli.add_argument(
        "--trials",
        type=int,
        choices=range(21),
        default=3,
        help="number of noisy trials, in addition to noiseless",
    )
    run_cli.add_argument(
        "--output", type=Path, default=Path("artifacts/gmat/replay.json.gz")
    )
    report = commands.add_parser("report", help="render Markdown from saved results")
    report.add_argument("--input", type=Path, default=RESULTS)
    report.add_argument("--output", type=Path, default=REPORT)
    args = cli.parse_args()
    if args.command == "generate":
        generate(args.gmat_root, args.cases, args.output_dir)
    elif args.command == "run":
        if len(set(args.cases)) != len(args.cases):
            cli.error("supply distinct cases")
        run(args)
    else:
        from .report import render

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            render(json.loads(gzip.decompress(args.input.read_bytes())))
        )


if __name__ == "__main__":
    main()
