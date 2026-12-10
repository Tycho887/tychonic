"""Render all denominators and physical errors directly from the trial archive."""

from collections import Counter
from math import sqrt
from statistics import median
from string import Template

from .reference import HERE

NAMES = {
    "calibrated": "Calibrated LM",
    "constrained": "Constrained",
    "projected_lm": "Projected LM",
    "projected_constrained": "Projected constrained",
}
PUBLIC = ("calibrated", "constrained")
CONTROL = ("projected_lm", "projected_constrained")
LABEL = {"leo": "LEO", "meo": "MEO", "geo": "GEO", "cislunar": "Lunar transfer"}


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def fmt(x):
    if x == 0:
        return "0"
    if abs(x) < 0.01 or abs(x) >= 1e5:
        return f"{x:.3g}"
    return f"{x:,.3f}".rstrip("0").rstrip(".")


def limits(values):
    return f"{fmt(median(values))} / {fmt(max(values))}" if values else "—"


def position(row, epoch="24h"):
    return row["endpoints"][epoch]["pos_m"]


def velocity(row, epoch="24h"):
    return row["endpoints"][epoch]["vel_m_s"]


def counts(entries, method):
    return [r["fits"][method] for r in entries if r["fits"][method]["status"] == "ok"]


def archive_groups(payload):
    grouped = {name: {} for name in payload["cases"]}
    for record in payload["records"]:
        name, trial = record["case"], record["trial"]
        if trial in grouped[name] or set(record["fits"]) != set(NAMES):
            raise ValueError(f"duplicate trial or missing methods in {name}/{trial}")
        for pair, methods in (("public", PUBLIC), ("parity", CONTROL)):
            complete = all(record["fits"][m]["status"] == "ok" for m in methods)
            if (pair in record["pairs"]) != complete:
                raise ValueError(f"inconsistent {pair} denominator in {name}/{trial}")
        grouped[name][trial] = record
    for name, records in grouped.items():
        if set(records) != set(range(payload["trials"] + 1)):
            raise ValueError(f"incomplete trial set for {name}")
    return grouped


def agreement(groups, pair):
    rows = []
    for name, group in groups.items():
        samples = [
            r["pairs"][pair] for t, r in group.items() if t and pair in r["pairs"]
        ]
        row = [LABEL[name], f"{len(samples)}/{len(group) - 1}"]
        for epoch in ("delivery", "1h", "24h"):
            row.append(limits([position(r, epoch) for r in samples]))
        row.append(limits([velocity(r) for r in samples]))
        rows.append(row)
    return table(
        [
            "Regime",
            "Both returned",
            "Delivery gap (m)",
            "+1 h gap (m)",
            "+24 h gap (m)",
            "+24 h gap (m/s)",
        ],
        rows,
    )


def median_runtime(entries, method):
    if not entries:
        return "—"
    return fmt(median(r["fits"][method]["seconds"] for r in entries))


def accuracy(groups):
    rows = []
    for name, group in groups.items():
        entries = [r for t, r in group.items() if t]
        for method in PUBLIC:
            sample = counts(entries, method)
            rows.append(
                [
                    LABEL[name],
                    NAMES[method],
                    f"{len(sample)}/{len(entries)}",
                    limits([r["hour_rmse_m"] for r in sample]),
                    limits([position(r) for r in sample]),
                    limits([velocity(r) for r in sample]),
                    limits([r["doppler_rms_hz"] for r in sample]),
                    median_runtime(entries, method),
                ]
            )
    return table(
        [
            "Regime",
            "Profile",
            "Returned",
            "Next-hour RMSE (m)",
            "+24 h error (m)",
            "+24 h error (m/s)",
            "Doppler RMS (Hz)",
            "Median attempt (s)",
        ],
        rows,
    )


def early_errors(groups):
    rows = []
    for name, group in groups.items():
        noisy = [r for t, r in group.items() if t]
        for method in PUBLIC:
            fits = counts(noisy, method)
            row = [LABEL[name], NAMES[method]]
            for epoch in ("delivery", "1h"):
                row.extend(
                    [
                        limits([position(f, epoch) for f in fits]),
                        limits([velocity(f, epoch) for f in fits]),
                    ]
                )
            rows.append(row)
    return table(
        [
            "Regime",
            "Profile",
            "Delivery (m)",
            "Delivery (m/s)",
            "+1 h (m)",
            "+1 h (m/s)",
        ],
        rows,
    )


def objective_gaps(groups):
    rows = []
    for name, group in groups.items():
        gaps = [
            abs(
                r["fits"]["projected_lm"]["projected_rss"]
                - r["fits"]["projected_constrained"]["projected_rss"]
            )
            for t, r in group.items()
            if t and "parity" in r["pairs"]
        ]
        rows.append([LABEL[name], len(gaps), limits(gaps)])
    return table(["Regime", "Noisy pairs", "Absolute projected RSS gap"], rows)


def noiseless(groups):
    rows = []
    for name, group in groups.items():
        record = group[0]
        for m in NAMES:
            fit = record["fits"][m]
            row = [LABEL[name], NAMES[m]]
            if fit["status"] == "ok":
                row.extend(fmt(position(fit, t)) for t in ("delivery", "1h", "24h"))
                row.extend([fmt(velocity(fit)), fmt(fit["doppler_rms_hz"])])
            else:
                row += [fit["error"], "—", "—", "—", "—"]
            rows.append(row)
    return table(
        [
            "Regime",
            "Profile",
            "Delivery error (m) or failure",
            "+1 h (m)",
            "+24 h (m)",
            "+24 h (m/s)",
            "Doppler RMS (Hz)",
        ],
        rows,
    )


def baseline(groups):
    rows = []
    for name, group in groups.items():
        b = group[0]["baseline"]
        rows.append(
            [
                LABEL[name],
                fmt(position(b, "delivery")),
                fmt(position(b)),
                fmt(b["doppler_rms_hz"]),
                fmt(b["az_rms_deg"]),
                fmt(b["el_rms_deg"]),
                f"{b['rank_at_seed']} / {len(b['projected_singular_values'])}",
                fmt(min(b["projected_singular_values"])),
                fmt(b["drag_001_rms_sigma"])
                if b["drag_001_rms_sigma"] is not None
                else "—",
            ]
        )
    return table(
        [
            "Regime",
            "Delivery (m)",
            "+24 h (m)",
            "Doppler RMS (Hz)",
            "Az RMS (°)",
            "El RMS (°)",
            "Projected rank / sampled axes",
            "Smallest scaled singular value",
            "Drag RMS (σ)",
        ],
        rows,
    )


def controls(groups):
    rows = []
    for name, group in groups.items():
        record = group[0]
        normal = record["pairs"].get("parity")
        for m in CONTROL:
            tight = record["tight"][m]
            rows.append(
                [
                    LABEL[name],
                    NAMES[m],
                    fmt(position(normal)) if normal else "—",
                    fmt(position(tight["change"])) if "change" in tight else "—",
                    fmt(tight["rss_change"]) if "rss_change" in tight else "—",
                    tight.get("error", "Returned"),
                ]
            )
    return table(
        [
            "Regime",
            "Method",
            "Noiseless +24 h solver gap (m)",
            "+24 h shift on tightening (m)",
            "Change in RSS",
            "Tight solve",
        ],
        rows,
    )


def audit(groups):
    rows = []
    for name, group in groups.items():
        hard = counts(group.values(), "constrained")
        orbit = counts(group.values(), "projected_constrained")
        methods = orbit + counts(group.values(), "projected_lm")
        rows.append(
            [
                LABEL[name],
                limits([abs(r["rss_replay_delta"]) for r in methods]),
                limits([r["drag"] for r in orbit if r["drag"] is not None]),
                limits([r["selected_excess_rad"] * 1e6 for r in hard]),
                limits([r["omitted_excess_rad"] * 1e6 for r in hard]),
            ]
        )
    return table(
        [
            "Regime",
            "Absolute RSS replay difference",
            "Control drag (m²/kg)",
            "Selected excess (µrad)",
            "Omitted excess (µrad)",
        ],
        rows,
    )


def target_and_bias(groups):
    rows = []
    for name, group in groups.items():
        noisy = [r for t, r in group.items() if t]
        for method in PUBLIC:
            fits = counts(noisy, method)
            row = [LABEL[name], NAMES[method]]
            for epoch in ("delivery", "24h"):
                within = sum(position(fit, epoch) <= 10 for fit in fits)
                row.append(f"{within}/{len(noisy)}")
            for axis in range(3):
                values = [fit["endpoints"]["24h"]["rtn_m"][axis] for fit in fits]
                row.append(fmt(sum(values) / len(values)) if values else "—")
            rows.append(row)
    return table(
        [
            "Regime",
            "Profile",
            "Delivery ≤10 m",
            "+24 h ≤10 m",
            "Mean R (m)",
            "Mean T (m)",
            "Mean N (m)",
        ],
        rows,
    )


def peak_memory(entries, method):
    peaks = [
        r["fits"][method]["peak_rss_mib"]
        for r in entries
        if "peak_rss_mib" in r["fits"][method]
    ]
    return fmt(max(peaks)) if peaks else "—"


def failures(groups):
    rows = []
    for name, group in groups.items():
        for m in NAMES:
            entries = [r for t, r in group.items() if t]
            errors = Counter(
                r["fits"][m]["error"].split(" after ")[0]
                for r in entries
                if r["fits"][m]["status"] != "ok"
            )
            rows.append(
                [
                    LABEL[name],
                    NAMES[m],
                    f"{len(counts(entries, m))}/{len(entries)}",
                    peak_memory(entries, m),
                    ", ".join(f"{n} × {e}" for e, n in errors.items()) or "—",
                ]
            )
    return table(
        [
            "Regime",
            "Method",
            "Returned",
            "Peak recorded RSS (MiB)",
            "Reported failures",
        ],
        rows,
    )


def coverage(payload):
    rows = []
    for name, schedule in payload["environment"]["schedules"].items():
        rows.append(
            [
                LABEL[name],
                schedule["rows"],
                schedule["contacts"],
                ", ".join(schedule["stations"]),
                f"{schedule['span_h']:.2f}",
                schedule["cadence_min"],
            ]
        )
    return table(
        [
            "Regime",
            "Epoch–station rows",
            "Contacts",
            "Stations",
            "Tracking span (h)",
            "Cadence (min)",
        ],
        rows,
    )


def verify_replayed_objectives(payload):
    for record in payload["records"]:
        rows = payload["environment"]["schedules"][record["case"]]["rows"]
        for section in ("fits", "tight", "leo_cost_check"):
            for method, fit in record.get(section, {}).items():
                if method == "calibrated" or fit["status"] != "ok":
                    continue
                difference = abs(
                    sqrt(fit["rss"] / rows) - sqrt(fit["projected_rss"] / rows)
                )
                if difference > 0.001:
                    raise ValueError(
                        f"{record['case']}/{record['trial']}/{method}: "
                        f"Doppler RSS replay differs by {difference:g} sigma RMS"
                    )


def overview(groups):
    noisy = [r for group in groups.values() for trial, r in group.items() if trial]
    paired = sum("public" in r["pairs"] for r in noisy)
    gaps = [
        position(group[0]["pairs"]["parity"])
        for group in groups.values()
        if "parity" in group[0]["pairs"]
    ]
    fits = [r["fits"][m] for r in noisy for m in PUBLIC]
    returned = [fit for fit in fits if fit["status"] == "ok"]
    text = ""
    if fits:
        delivery = sum(position(fit, "delivery") <= 10 for fit in returned)
        forecast = sum(position(fit) <= 10 for fit in returned)
        text = (
            f"Of **{len(fits)} noisy public-profile attempts**, **{delivery}** "
            "delivered an orbit within 10 m of GMAT at the last observation and "
            f"**{forecast}** "
            "met that target at +24 h. "
        )
    text += (
        f"Both public profiles returned an orbit in **{paired} of {len(noisy)}** "
        "noisy trials."
    )
    if gaps:
        text += (
            f" On noiseless Doppler alone, both solvers returned in "
            f"{len(gaps)} of {len(groups)} regimes, with a maximum "
            f"+24 h separation of **{fmt(max(gaps))} m**."
        )
    return text


def render(payload):
    groups = archive_groups(payload)
    verify_replayed_objectives(payload)
    current = "orbit_columns" in next(iter(groups.values()))[0]["baseline"]
    if current:
        profile_settings = (
            "Both solvers use six Cartesian parameters on the high-altitude coasts. "
            "The public and control LM fits use a relative cost tolerance of 10⁻⁸."
        )
        memory_history = (
            "The previous configuration exhausted that guard on GEO projected "
            "constrained seeds 2 and 3. "
            "[Original comparison](gmat-validation-baseline.md)"
        )
    else:
        profile_settings = (
            "This historical run fitted seven parameters in all constrained solves. "
            "Above LEO the LM fits used six. Ordinary LM cost tolerance was 10⁻¹²."
        )
        memory_history = "This historical run used the original dense-history sampler."
    return Template((HERE / "report.md.in").read_text()).substitute(
        trials=payload["trials"],
        profile_settings=profile_settings,
        memory_history=memory_history,
        archive="results.json.gz" if current else "results-before-regimes.json.gz",
        overview=overview(groups),
        target=target_and_bias(groups),
        public=agreement(groups, "public"),
        parity=agreement(groups, "parity"),
        accuracy=accuracy(groups),
        early=early_errors(groups),
        objectives=objective_gaps(groups),
        noiseless=noiseless(groups),
        baseline=baseline(groups),
        controls=controls(groups),
        audit=audit(groups),
        failures=failures(groups),
        coverage=coverage(payload),
    )
