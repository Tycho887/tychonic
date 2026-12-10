"""One Linux fit worker. Apply limits before loading numerical libraries."""

import json
import os
import resource
import sys
from pathlib import Path

MEMORY_MIB = 1024
TIMEOUT_S = 90


def main():
    case_name, trial, method, mode, output_path = sys.argv[1:]
    cap = MEMORY_MIB * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    os.nice(10)

    from .study import Case, attempt

    case = Case(case_name)
    data, _ = case.measurements(int(trial))
    if method == "baseline":
        output = dict(result=case.baseline(), arc=None)
    else:
        result, arc = attempt(
            case,
            method,
            data,
            tight=mode == "tight",
        )
        output = dict(result=result, arc=None if arc is None else arc.tolist())
    output["result"]["peak_rss_mib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )
    Path(output_path).write_text(json.dumps(output, allow_nan=False))


if __name__ == "__main__":
    main()
