"""Compare matched pushes at three points on the torso, independently of certification."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from statistics import median

FIGURE = "recovery_locations.png"
_LABELS = {"center": "Center", "forward_torso": "Forward torso", "rear_torso": "Rear torso"}
_ANGLES = ("yaw", "roll", "pitch")
_Row = dict[str, str]
_Groups = dict[str, list[_Row]]
logger = logging.getLogger(__name__)


def _matched(stage: Path) -> tuple[_Groups, list[_Row]] | None:
    from ..recovery_location_probe import load_probe

    probe = load_probe(stage)
    if probe is None:
        return None
    episodes, events = probe
    by_seed: dict[str, dict[int, _Row]] = {place: {} for place in _LABELS}
    for row in episodes:
        by_seed[row["location"]][int(row["panel_seed"])] = row
    seeds = sorted(by_seed["center"])
    if (
        not seeds
        or len(episodes) != len(seeds) * len(_LABELS)
        or any(sorted(rows) != seeds for rows in by_seed.values())
    ):
        raise ValueError("Push locations must have the same distinct seeds")
    return {place: [rows[seed] for seed in seeds] for place, rows in by_seed.items()}, events


def _peaks(rows: list[_Row], axis: str) -> list[float]:
    return [float(row[f"peak_abs_{axis}_deg"]) for row in rows]


def _changes(rows: list[_Row], center: list[_Row], axis: str) -> list[float]:
    """Subtract the center measurement within each seed before aggregating."""
    return [a - b for a, b in zip(_peaks(rows, axis), _peaks(center, axis), strict=True)]


def _successes(rows: list[_Row]) -> str:
    return f"{sum(row['success'] == 'True' for row in rows)}/{len(rows)}"


def summary_lines(stage: Path) -> list[str]:
    """Include all matched episodes, including early terminations, in the rotation comparison."""
    try:
        panel = _matched(stage)
        if panel is None:
            return []
        groups, events = panel
        center = groups["center"]
        lines = [
            f"Push location comparison · {len(center)} matched seeds · diagnostic only",
            "  Success requires surviving the horizon and recovering from all scored pushes, with at least one scored.",
            "  Angles show median episode peaks relative to reset. Early endings shorten the observation time.",
        ]
        for place, label in _LABELS.items():
            rows = groups[place]
            scored = [r for r in events if r["location"] == place and r["scored"] == "True"]
            recovered = sum(r["recovered"] == "True" for r in scored)
            pushes = f"recovered {recovered}/{len(scored)} scored pushes" if scored else "no scored pushes"
            survived = sum(r["full_horizon"] == "True" for r in rows)
            lines.append(f"  {label} · success {_successes(rows)} · survived {survived}/{len(rows)} · {pushes}")
            offset = ", ".join(f"{float(rows[0][f'offset_{axis}_m']):.4g}" for axis in "xyz")
            torque = max(float(r["peak_torque_nm"]) for r in rows)
            lines.append(
                f"    {rows[0]['body_name']} · local offset (x, y, z) ({offset}) m · peak sampled torque {torque:.4g} N·m"
            )
            angles = " · ".join(f"{axis} {median(_peaks(rows, axis)):.2f}°" for axis in _ANGLES)
            lines.append(f"    Peak absolute angles · {angles}")
            if place != "center":
                gains = sum(
                    a["success"] == "True" and b["success"] == "False" for a, b in zip(rows, center, strict=True)
                )
                losses = sum(
                    a["success"] == "False" and b["success"] == "True" for a, b in zip(rows, center, strict=True)
                )
                changes = " · ".join(f"{axis} {median(_changes(rows, center, axis)):+.2f}°" for axis in _ANGLES)
                lines.append(f"    Successful episodes compared with center · gained {gains} · lost {losses}")
                lines.append(f"    Median paired change in peak absolute angles · {changes}")
        return [*lines, ""]
    except (OSError, csv.Error, TypeError, KeyError, ValueError):
        logger.warning("Skipping inconsistent push location diagnostics in %s", stage, exc_info=True)
        return []


def plot_panel(stage: Path, destination: Path, *, title: str = "Recover") -> None:
    """Align outcomes with the change in peak absolute yaw on each matched seed."""
    panel = _matched(stage)
    if panel is None:
        return
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    groups, _ = panel
    center = groups["center"]
    count = len(center)
    fig = Figure(figsize=(max(10, min(18, 3 + 0.25 * count)), 6.6), layout="constrained")
    outcomes, angles = fig.subplots(2, sharex=True, height_ratios=(1, 1.5))
    ink = "#1e3447"
    fig.suptitle(f"{title}   /   Push location comparison", fontsize=16, fontweight="bold", color=ink)
    colors = {"Success": "#007e71", "Survived with a miss": "#af6600", "Did not survive": "#a63945"}
    symbols = {"Success": "✓", "Survived with a miss": "–", "Did not survive": "×"}
    for i, rows in enumerate(groups.values()):
        status = [
            "Success"
            if r["success"] == "True"
            else "Survived with a miss"
            if r["full_horizon"] == "True"
            else "Did not survive"
            for r in rows
        ]
        outcomes.bar(range(count), 0.91, bottom=i - 0.455, width=0.94, color=[colors[s] for s in status])
        if count <= 80:
            for j, outcome in enumerate(status):
                outcomes.text(j, i, symbols[outcome], color="white", ha="center", va="center", weight="bold")
    outcomes.set_yticks(range(3), [f"{_LABELS[k]}   {_successes(rows)}" for k, rows in groups.items()])
    outcomes.set_ylim(2.5, -0.5)
    outcomes.set_title(
        f"Successful episodes across {count} matched seeds    ·    Diagnostic only", loc="left", color=ink
    )
    outcomes.legend(
        handles=[Patch(color=color, label=f"{symbols[label]}  {label}") for label, color in colors.items()],
        loc="upper left",
        bbox_to_anchor=(0, 0),
        ncol=3,
        frameon=False,
        borderaxespad=0,
    )
    outcomes.tick_params(axis="both", length=0)
    outcomes.spines[:].set_visible(False)

    angles.axhline(0, color=ink, lw=1)
    for place, shift, marker, color in (("forward_torso", -0.13, "o", "#3266aa"), ("rear_torso", 0.13, "D", "#9b4e87")):
        change = _changes(groups[place], center, "yaw")
        x = [j + shift for j in range(count)]
        angles.vlines(x, 0, change, colors=color, linewidth=1.3, alpha=0.6)
        angles.scatter(x, change, marker=marker, color=color, s=28, label=_LABELS[place], zorder=3)
    angles.set_title("Change in peak absolute yaw from center (°)", loc="left", color=ink)
    angles.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2, borderaxespad=0)
    angles.set_axisbelow(True)
    angles.grid(axis="y", color="#dee5e9")
    angles.spines[:].set_visible(False)
    angles.set_xlim(-0.5, count - 0.5)
    step = (count + 49) // 50
    angles.set_xticks(range(0, count, step), [r["panel_seed"] for r in center[::step]], rotation=60, fontsize=8)
    angles.set_xlabel("Panel seed   ·   Positive values indicate more rotation than the center push.")
    fig.savefig(destination, dpi=140)
