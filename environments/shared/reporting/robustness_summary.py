"""Paired Follow diagnostics. Each reset counts once, including an early fall."""

from __future__ import annotations

import math
from collections import Counter
from statistics import fmean
from typing import Any

import numpy as np

_BOOTSTRAP_SAMPLES = 10_000
_BOOTSTRAP_SEED = 0
_METRICS = {
    "tracking_fraction": (1, ".1%"),
    "stance_slip_speed_mps": (1000, ".2f"),
    "min_pair_alternation_index": (1, ".3f"),
    "peak_1s_load_ratio": (1, ".2f"),
}
_FLAGS = ("success", "survived", "stop_exposed", "turn_exposed")


def paired_change(baseline: set[int], passed: set[int], n: int) -> dict[str, Any]:
    """Resample complete reset pairs. Repeated timesteps within a start are never independent draws."""
    lost = sorted(baseline - passed)
    rescued = sorted(passed - baseline)
    # Each resampled pair contributes -1, +1 or 0. Drawing the three counts
    # directly gives the paired bootstrap without depending on panel order.
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    counts = np.array([len(lost), len(rescued), n - len(lost) - len(rescued)])
    draws = rng.multinomial(n, counts / n, size=_BOOTSTRAP_SAMPLES)
    delta = 100.0 * (draws[:, 1] - draws[:, 0]) / n
    return {
        "lost": len(lost),
        "rescued": len(rescued),
        "lost_seeds": lost,
        "rescued_seeds": rescued,
        "success_delta_pp": 100.0 * (len(rescued) - len(lost)) / n,
        "success_delta_ci95_pp": np.quantile(delta, [0.025, 0.975], method="nearest").tolist(),
    }


def _validate(row: dict[str, Any]) -> None:
    if not all(isinstance(row.get(key), bool) for key in _FLAGS):
        raise ValueError("Missing or invalid episode outcome or exposure")
    reasons = row.get("failures")
    if not isinstance(reasons, list) or not all(isinstance(reason, str) and reason for reason in reasons):
        raise ValueError("Expected a list of failure keys")
    if row["success"] == bool(reasons) or (row["success"] and not row["survived"]):
        raise ValueError("Inconsistent episode outcome")
    observed, settled = row.get("observed_restarts"), row.get("settled_restarts")
    if type(observed) is not int or type(settled) is not int or not 0 <= settled <= observed:
        raise ValueError("Expected settled and observed restart counts")
    for key in _METRICS:
        if key not in row:
            raise ValueError(f"Missing episode metric {key}")
        value = row[key]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid episode metric {key}")


def summarize(rows: list[dict[str, Any]], seeds: list[int], conditions: list[str]) -> dict[str, Any]:
    """Refuse partial panels. Compare conditions by reset seed, never by row position."""
    expected = set(seeds)
    if not seeds or len(expected) != len(seeds):
        raise ValueError("Expected distinct reset seeds")
    if "baseline" not in conditions or len(set(conditions)) != len(conditions):
        raise ValueError("Expected a baseline and distinct stress conditions")
    panels: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in conditions}
    for row in rows:
        name, seed = row.get("condition"), row.get("seed")
        if name not in panels or type(seed) is not int or seed not in expected:
            raise ValueError(f"Unexpected condition or reset seed {name} / {seed}")
        if seed in panels[name]:
            raise ValueError(f"Duplicate row for {name} / {seed}")
        _validate(row)
        panels[name][seed] = row

    n = len(seeds)
    records: dict[str, dict[str, Any]] = {}
    baseline = {seed for seed, row in panels["baseline"].items() if row["success"]}
    for name, panel in panels.items():
        if missing := expected.difference(panel):
            raise ValueError(f"Missing {name} rows for seeds {sorted(missing)}")
        passed = {seed for seed, row in panel.items() if row["success"]}
        failures = Counter(reason for row in panel.values() for reason in row["failures"])
        measured = {key: [row[key] for row in panel.values() if row[key] is not None] for key in _METRICS}
        loads = measured["peak_1s_load_ratio"]
        over = sorted(
            seed
            for seed, row in panel.items()
            if row["peak_1s_load_ratio"] is not None and row["peak_1s_load_ratio"] > 1.0
        )
        survived = sum(row["survived"] for row in panel.values())
        over_drives = Counter(drive for seed in over for drive in panel[seed]["over_rating_drives"])
        records[name] = {
            "episodes": n,
            "successes": len(passed),
            "success_rate": len(passed) / n,
            "survived": survived,
            "survival_rate": survived / n,
            "stop_episodes": sum(row["stop_exposed"] for row in panel.values()),
            "turn_episodes": sum(row["turn_exposed"] for row in panel.values()),
            "observed_restarts": sum(row["observed_restarts"] for row in panel.values()),
            "settled_restarts": sum(row["settled_restarts"] for row in panel.values()),
            "failure_counts": dict(sorted(failures.items())),
            "failed_seeds": sorted(expected - passed),
            "metrics": {
                key: {"measured": len(values), "mean": fmean(values) if values else None}
                for key, values in measured.items()
            },
            "max_1s_load_ratio": max(loads, default=None),
            "max_1s_rms_nm": max(
                (row["peak_1s_rms_nm"] for row in panel.values() if row.get("peak_1s_rms_nm") is not None), default=None
            ),
            "over_rating_episodes": len(over),
            "over_rating_seeds": over,
            "over_rating_drive_counts": dict(sorted(over_drives.items())),
        }
        if name != "baseline":
            records[name].update(paired_change(baseline, passed, n))

    stresses = [name for name in conditions if name != "baseline"]
    lowest = min((records[name]["successes"] for name in stresses), default=None)
    return {
        "diagnostic_only": True,
        "episodes": len(rows),
        "paired_resets": n,
        "bootstrap": {"samples": _BOOTSTRAP_SAMPLES, "seed": _BOOTSTRAP_SEED, "unit": "reset pair"},
        "conditions": records,
        "worst_conditions": sorted(name for name in stresses if records[name]["successes"] == lowest),
    }


def _condition_label(change: dict[str, float]) -> str:
    if "friction" in change:
        return f"Friction {change['friction']:g}"
    if "delay_ms" in change:
        return f"Delay {change['delay_ms']:g} ms"
    if "payload_kg" in change:
        return f"Payload {change['payload_kg']:g} kg"
    if "mass_scale" in change:
        return f"Mass and inertia × {change['mass_scale']:g}"
    if "joint_zero_deg" in change:
        return f"Joint zero ±{change['joint_zero_deg']:g}°"
    return "Baseline"


def render_summary(summary: dict[str, Any], manifest: dict[str, Any]) -> str:
    """Produce a standalone Markdown screen with counts and seeds for replay."""
    n, records = summary["paired_resets"], summary["conditions"]
    conditions = manifest["suite"]["conditions"]
    labels = {name: _condition_label(conditions[name]) for name in records}
    evaluation = manifest["evaluation"]
    baseline = "Baseline uses the model’s ordinary evaluation settings."
    if evaluation.get("randomize_friction") and evaluation.get("actuation_delay_eval_s") is not None:
        low, high = evaluation["randomize_friction"]
        delay_ms = 1000 * evaluation["actuation_delay_eval_s"]
        baseline = f"Baseline friction ranges from {low:g} to {high:g}, actuation delay is {delay_ms:g} ms and there is no added payload."
    if manifest["controller"] == "zero":
        baseline += " Zero action is a control for the simulator. It does not measure a trained policy."
    robot = manifest.get("embodiment", "robot") == "robot"
    lines = [
        f"# {manifest.get('display_name', 'Land model')} · Follow Direction robustness",
        "",
        f"Simulation diagnostic only · {manifest['controller']} · {manifest['panel']} panel · "
        f"{n} paired reset{'s' if n != 1 else ''} · {summary['episodes']} episodes · {manifest['runtime_s']:.1f} s wall time",
        "",
        baseline,
        "",
        "| Condition | Success | Survival | Lost | Rescued | Change (pp) | 95% interval (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, record in records.items():
        comparison = "— | — | — | —"
        if name != "baseline":
            lo, hi = record["success_delta_ci95_pp"]
            comparison = (
                f"{record['lost']} | {record['rescued']} | {record['success_delta_pp']:+.1f} | {lo:.1f} to {hi:.1f}"
            )
        lines.append(
            f"| {labels[name]} | {record['successes']}/{n} ({record['success_rate']:.1%}) | "
            f"{record['survived']}/{n} ({record['survival_rate']:.1%}) | {comparison} |"
        )
    lines.extend(
        [
            "",
            f"Lowest success among stress conditions — {', '.join(labels[key] for key in summary['worst_conditions'])}."
            if summary["worst_conditions"]
            else "Baseline only. Additional stresses are disabled.",
            "",
            "Change is the success difference from baseline in percentage points. Lost and rescued count "
            "baseline successes that failed and baseline failures that succeeded. Intervals use "
            f"{summary['bootstrap']['samples']:,} paired bootstrap samples. A zero-width interval on a small "
            "panel cannot establish equivalence or predict performance on new seeds.",
            "",
            "## Exposure and motion",
            "",
            "| Condition | Stops | Turns | Restarts settled | Tracking | Slip (mm/s) | Alternation |"
            + (" Peak torque (N·m) | Peak load | Over rating |" if robot else ""),
            "|---|---:|---:|---:|---:|---:|---:|" + ("---:|---:|---:|" if robot else ""),
        ]
    )
    for name, record in records.items():
        metrics = record["metrics"]
        values = []
        for key, (factor, spec) in _METRICS.items():
            value = record["max_1s_load_ratio"] if key == "peak_1s_load_ratio" else metrics[key]["mean"]
            values.append("—" if value is None else format(value * factor, spec))
        measured = metrics["peak_1s_load_ratio"]["measured"]
        over = f"{record['over_rating_episodes']}/{measured}" if measured else "—"
        if robot:
            torque = record["max_1s_rms_nm"]
            values.insert(-1, "—" if torque is None else f"{torque:.3f}")
            values.append(over)
        else:
            values.pop()
        restarts = record["observed_restarts"]
        settled = f"{record['settled_restarts']}/{restarts}" if restarts else "—"
        lines.append(
            f"| {labels[name]} | {record['stop_episodes']}/{n} | {record['turn_episodes']}/{n} | "
            f"{settled} | {' | '.join(values)} |"
        )
    lines.extend(
        [
            "",
            "Stops and turns count exposed episodes. Restarts count observed, eligible starts after a stop. "
            "Tracking, stance slip and minimum pair alternation are "
            "episode means over measured values."
            + (
                " Peak torque is the largest one-second RMS drive torque. Peak load is the highest ratio "
                "to a provisional continuous rating. Over rating counts measured episodes above 1.0. "
                "A dash indicates no complete window or no applicable rating."
                if robot
                else ""
            ),
            "",
            "## Failures and replay seeds",
            "",
        ]
    )
    for name, record in records.items():
        reasons = ", ".join(f"`{key}` × {count}" for key, count in record["failure_counts"].items())
        details = [
            f"{reasons}. Failed seeds {record['failed_seeds']}." if reasons else "All episodes met the Follow criteria."
        ]
        if record.get("lost"):
            details.append(f"Lost seeds {record['lost_seeds']}.")
        if record.get("rescued"):
            details.append(f"Rescued seeds {record['rescued_seeds']}.")
        if record["over_rating_seeds"]:
            details.append(f"Above rating on seeds {record['over_rating_seeds']}.")
            counts = ", ".join(f"`{name}` × {n}" for name, n in record["over_rating_drive_counts"].items())
            details.append(f"Drives over rating by episode count — {counts}.")
        lines.append(f"- **{labels[name]}** · {' '.join(details)}")
    return "\n".join(lines) + "\n"
