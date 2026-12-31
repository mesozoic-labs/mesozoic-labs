"""Recover's descriptive panel report. Certification reads only the judge's original evidence."""

from __future__ import annotations

import csv
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Sequence

from ..curriculum.gate_resolver import (
    GateResolutionError,
    paired_differences_from_resolution,
    require_gate_resolution,
    required_paired_nulls,
    thresholds_from_resolution,
)
from ..curriculum.recovery_gate import paired_difference_lcb
from ..file_io import sha256_file
from ..recovery_evaluation import RecoveryBinding, ShoveRecord
from ..run_layout import (
    GATE_RESOLUTION_FILENAME,
    RECOVERY_PANEL_CSV,
    RECOVERY_SHOVES_CSV,
    recovery_filename,
    stage_file,
)

logger = logging.getLogger(__name__)
FIGURE = "recovery_panel.png"
EVENTS = recovery_filename("events", "policy")
Row = dict[str, str]


def _read(stage: Path, name: str) -> list[Row]:
    with stage_file(stage, name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@dataclass
class Panel:
    episodes: list[Row]
    events: list[Row]
    scored: list[Row]


def _load(stage: Path) -> Panel | None:
    """Never mix optional diagnostics with a different handoff or a partial rerun."""
    if not stage_file(stage, EVENTS).is_file():
        return None
    episodes = _read(stage, RECOVERY_PANEL_CSV)
    events = _read(stage, EVENTS)
    shoves = _read(stage, RECOVERY_SHOVES_CSV)
    if not episodes or not events:
        return None
    for row in [*episodes, *events, *shoves]:
        if any(row.get(k) != episodes[0].get(k) for k in RecoveryBinding.__dataclass_fields__):
            raise ValueError("stale recovery diagnostics")
    scored = [r for r in events if r["scored"] == "True"]
    for event, shove in zip(scored, shoves, strict=True):
        if any(event[k] != shove[k] for k in ShoveRecord.__dataclass_fields__):
            raise ValueError("recovery telemetry disagrees with scored pushes")
    if {e["panel_seed"] for e in episodes} != {r["panel_seed"] for r in events}:
        raise ValueError("incomplete recovery telemetry")
    return Panel(episodes, events, scored)


def _fraction(rows: Sequence[Row]) -> str:
    return f"{sum(r['recovered'] == 'True' for r in rows)}/{len(rows)}"


def _summary(panel: Panel) -> list[str]:
    scored = panel.scored
    delivered = [r for r in panel.events if r["delivered"] == "True"]
    survived = [e for e in panel.episodes if e["full_horizon"] == "True"]
    reasons = Counter(r["failure_reason"] for r in scored if r["recovered"] == "False")
    directions: dict[tuple[float, str], list[Row]] = defaultdict(list)
    ordinal: dict[int, list[Row]] = defaultdict(list)
    for r in scored:
        directions[float(r["force_n"]), r["sector"]].append(r)
        ordinal[int(r["push_index"]) + 1].append(r)
    lines = [
        "Recovery diagnostics (selected policy)",
        f"  Survived {len(survived)}/{len(panel.episodes)} episodes · survived with a miss {sum(e['success'] == 'False' for e in survived)}",
        f"  Scheduled {len(panel.events)} · unreached {len(panel.events) - len(delivered)} · delivered {len(delivered)}"
        f" · late and unscored {len(delivered) - len(scored)}",
        f"  Partial pulses {sum(r['partial'] == 'True' for r in delivered)}"
        f" · scored windows overlapping the next push {sum(r['overlap'] == 'True' for r in scored)}",
        f"  Recovered {_fraction(scored)} scored pushes · by push number "
        + "  ".join(f"#{i} {_fraction(ordinal[i])}" for i in sorted(ordinal)),
    ]
    for force in sorted({f for f, _ in directions}):
        lines.append(
            f"  Recovered at {force:.4g} N by world direction (±45°)  "
            + "  ".join(
                f"{sector} {_fraction(directions[force, sector])}"
                for sector in ("+X", "-X", "+Y", "-Y")
                if (force, sector) in directions
            )
        )
    if reasons:
        lines.append("  Misses  " + " · ".join(f"{key.replace('_', ' ')} {n}" for key, n in reasons.most_common()))
        blockers: Counter[str] = Counter()
        for row in scored:
            if row["recovered"] == "False":
                for label in row["blockers"].split():
                    blockers[label.split("=")[0]] += 1
        if blockers:
            lines.append(
                "  Missed windows exceeding each limit (can overlap)  "
                + " · ".join(f"{k} {n}" for k, n in blockers.most_common())
            )
    delays = [float(r["entry_delay_s"]) for r in scored if r["recovered"] == "True"]
    if delays:
        lines.append(
            f"  Time to stable entry on recovered pushes · median {median(delays):.3f} s · slowest {max(delays):.3f} s"
        )
    if scored:
        landings = [float(r["peak_landing_bw"]) for r in scored if r["peak_landing_bw"]]
        drift = [float(r["drift_after_confirmation_m"]) for r in scored if r["drift_after_confirmation_m"]]
        lines.extend(
            [
                f"  Response windows · peak drift {max(float(r['peak_drift_m']) for r in scored):.3f} m"
                f" · peak tilt {max(float(r['peak_tilt_deg']) for r in scored):.1f}°"
                f" · peak floor load {max(float(r['peak_floor_bw']) for r in scored):.2f} body weights",
                f"  Airborne {sum(float(r['airborne_s']) for r in scored):.3f} s"
                f" · touchdowns {sum(int(r['touchdowns']) for r in scored)}"
                f" · paired landings {sum(int(r['paired_landings']) for r in scored)}",
            ]
        )
        if landings:
            lines.append(f"  Peak load on touchdown steps {max(landings):.2f} body weights")
        if drift:
            lines.append(
                f"  From confirmation to the next push · median drift {median(drift):.3f} m · peak {max(drift):.3f} m"
            )
    return [*lines, ""]


def example_seeds(stage_dir: Path, checkpoint: str, normalization: str) -> list[int]:
    """Pick the slowest successful return and the first failure for fresh, labelled replays."""
    panel = _load(stage_dir)
    if panel is None:
        return []
    identity = panel.episodes[0]
    if (identity.get("checkpoint_sha256"), identity.get("normalization_sha256")) != (
        sha256_file(checkpoint),
        sha256_file(normalization),
    ):
        logger.warning("Ignoring replay examples from a different checkpoint pair")
        return []
    wins = {e["panel_seed"] for e in panel.episodes if e["success"] == "True"}
    slowest = max(
        (r for r in panel.scored if r["panel_seed"] in wins), key=lambda r: float(r["entry_delay_s"]), default=None
    )
    miss = next((r for r in panel.scored if r["recovered"] == "False"), None)
    if miss is None:
        miss = next((r for r in panel.episodes if r["success"] == "False"), None)
    return [int(row["panel_seed"]) for row in (slowest, miss) if row]


def _parent_comparison(stage: Path, panel: Panel) -> list[str]:
    name = recovery_filename("episodes", "hold")
    if not stage_file(stage, name).is_file():
        return []
    parent = _read(stage, name)
    if (
        not parent
        or len(parent) != len(panel.episodes)
        or any(
            not held.get("resolution_sha256")
            or held["resolution_sha256"] != policy.get("resolution_sha256")
            or held["panel_seed"] != policy["panel_seed"]
            or held["success"] not in ("True", "False")
            for held, policy in zip(parent, panel.episodes, strict=True)
        )
    ):
        return []
    wins = sum(h["success"] == "False" and p["success"] == "True" for h, p in zip(parent, panel.episodes, strict=True))
    losses = sum(
        h["success"] == "True" and p["success"] == "False" for h, p in zip(parent, panel.episodes, strict=True)
    )
    return [
        f"  Hold parent under the same pushes · {sum(h['success'] == 'True' for h in parent)}/{len(parent)} successful episodes"
        f" · Recover gained {wins} and lost {losses}"
    ]


def _control_comparisons(stage: Path, panel: Panel) -> list[str]:
    """Expose both controls behind the lowest paired bound, using the frozen outcomes."""
    if not stage_file(stage, GATE_RESOLUTION_FILENAME).is_file():
        return []
    identity = panel.episodes[0]
    resolution = require_gate_resolution(stage, current_task_sha256=identity["task_sha256"])
    if resolution["resolution_sha256"] != identity["resolution_sha256"]:
        raise ValueError("recovery diagnostics refer to a different frozen panel")
    limits = thresholds_from_resolution(resolution)
    outcomes = {int(e["panel_seed"]): e["success"] == "True" for e in panel.episodes}
    dt = float(panel.events[0]["control_dt_s"])
    lines = [
        f"  Entry within {limits.t_recover_steps * dt:.3f} s · continuous dwell {limits.dwell_steps * dt:.3f} s",
        f"  Required episode LCB95 {limits.min_recovery_success_lcb:.4f}"
        + (
            f" · paired gain LCB95 {limits.min_paired_success_delta_lcb:.4f}"
            if limits.min_paired_success_delta_lcb is not None
            else ""
        ),
    ]
    for name in required_paired_nulls(resolution["evaluation_spec"]):
        differences = paired_differences_from_resolution(resolution, outcomes, null_controller_id=name)
        count = resolution["null_manifest"][name]["n_successes"]
        lines.append(
            f"  Frozen {name.replace('_', ' ')} · {count}/{len(outcomes)} successful episodes"
            f" · Recover gained {differences.count(1)} and lost {differences.count(-1)}"
            f" · paired gain LCB95 {paired_difference_lcb(differences):+.4f}"
        )
    return lines


def summary_lines(stage_dir: Path) -> list[str]:
    """Historical and incomplete runs can lack these advisory rows."""
    try:
        panel = _load(stage_dir)
        if not panel:
            return []
        lines = _summary(panel)
        lines[1:1] = _control_comparisons(stage_dir, panel)
        lines[-1:-1] = _parent_comparison(stage_dir, panel)
        return lines
    except (OSError, csv.Error, GateResolutionError, KeyError, TypeError, ValueError, AttributeError):
        logger.warning("Skipping inconsistent recovery diagnostics in %s", stage_dir, exc_info=True)
        return []


def plot_panel(stage_dir: Path, destination: Path, *, title: str = "Recover") -> None:
    """Compare the scored windows with actual disturbance times, one horizontal lane per seed."""
    panel = _load(stage_dir)
    if panel is None:
        return
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    count = len(panel.episodes)
    fig = Figure(figsize=(12, max(4.2, 2.1 + 0.24 * count)), layout="constrained")
    ax = fig.subplots()
    dt = float(panel.events[0]["control_dt_s"])
    colors = {
        "Push": "#3266aa",
        "Returning": "#ecb751",
        "Stable dwell": "#00866d",
        "Miss": "#bf4933",
        "Unscored": "#8a719f",
    }
    seeds = [r["panel_seed"] for r in panel.episodes]
    lengths = {e["panel_seed"]: int(e["length"]) for e in panel.episodes}
    for j, e in enumerate(panel.episodes):
        end = lengths[e["panel_seed"]] * dt
        ax.barh(j, end, height=0.6, color="#e2e8ec")
        if e["full_horizon"] != "True":
            ax.scatter(end, j, marker="x", color=colors["Miss"], s=27, zorder=4)
    for row in panel.events:
        if row["delivered"] != "True":
            continue
        j = seeds.index(row["panel_seed"])
        length = lengths[row["panel_seed"]]
        start, end = int(row["start_step"]), int(row["end_step"])
        entry = int(row["recovery_step"])
        scored = row["scored"] == "True"
        ax.barh(
            j - 0.16,
            int(row["delivered_steps"]) * dt,
            left=start * dt,
            height=0.34,
            color=colors["Push" if scored else "Unscored"],
        )
        if not scored:
            continue
        if entry >= 0:
            ax.barh(j + 0.16, (entry - end) * dt, left=end * dt, height=0.31, color=colors["Returning"])
            ax.barh(j + 0.16, int(row["dwell_steps"]) * dt, left=entry * dt, height=0.31, color=colors["Stable dwell"])
        else:
            stop = min(length, int(row["deadline_step"]) + int(row["dwell_steps"]))
            ax.barh(j + 0.16, max(0, stop - end) * dt, left=end * dt, height=0.31, color=colors["Miss"])
    ax.set_yticks(range(count), seeds, fontsize=8)
    ax.set_ylim(count - 0.35, -0.65)
    ax.set_xlim(left=0)
    ax.set_xlabel("Simulation time (s)     ×  Early termination or fall")
    ax.set_ylabel("Panel seed")
    ax.set_title(
        f"{title}   /   {_fraction(panel.scored)} scored pushes recovered     ·     {sum(e['success'] == 'True' for e in panel.episodes)}/{count} successful episodes",
        loc="left",
        pad=33,
    )
    ax.legend(
        handles=[Patch(color=c, label=name) for name, c in colors.items()],
        frameon=False,
        ncol=5,
        loc="lower left",
        bbox_to_anchor=(0, 1),
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(destination, dpi=140)
