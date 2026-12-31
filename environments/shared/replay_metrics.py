"""Frame-aligned land replay measurements, independent of the certification panels."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .direction_commands import wrap_angle
from .gait import DEBOUNCE_S, events


def _value(pose: dict[str, float], key: str) -> float | None:
    value = pose.get(key)
    return value if value is not None and math.isfinite(value) else None


def _command(pose: dict[str, float], time_s: float, previous: int | None) -> dict[str, Any]:
    # The step info describes the executed command. The returned observation can
    # already contain a different one. Both speeds are per step, in m/s.
    speed = _value(pose, "desired_speed")
    event = _value(pose, "command_event_id")
    start = _value(pose, "command_event_start_s")
    actual = _value(pose, "actual_heading")
    target = _value(pose, "desired_heading")
    if speed is None or speed <= 0 or not pose.get("heading_active", True):
        target = None  # A stop has no target bearing, even if the controller remembers one.
    error = wrap_angle(target - actual) if target is not None and actual is not None else None
    return {
        "command_event_id": int(event) if event is not None else None,
        "command_changed": event is not None and previous is not None and event != previous,
        "command_elapsed_s": time_s - start if start is not None and start <= time_s else None,
        "tracking_dwell_s": _value(pose, "tracking_dwell_s"),
        "desired_speed": speed,
        "actual_speed": _value(pose, "actual_speed"),
        "desired_heading_deg": math.degrees(target) if target is not None else None,
        "actual_heading_deg": math.degrees(actual) if actual is not None else None,
        "heading_error_deg": math.degrees(error) if error is not None else None,
    }


def _add_strides(rows: list[dict[str, Any]], dt: float, floor_keys: list[str]) -> None:
    """Last completed stride in this moving command, from two touchdowns of one limb.

    Measure horizontal root displacement over that interval. As for Recover,
    use the floor recorder's debounced edges and skip incomplete channels.
    """
    minimum = events.steps_for(DEBOUNCE_S, dt)
    landings: dict[int, list[str]] = {}
    for key in floor_keys:
        if key.endswith("_floor_down") and all(row[key] is not None for row in rows):
            down = np.array([row[key] for row in rows], dtype=bool)
            for index in events.rising_edges(events.debounce(down, minimum)):
                landings.setdefault(int(index), []).append(key.removesuffix("_floor_down"))

    previous: dict[str, int] = {}
    limb = frequency = distance = None
    for index, row in enumerate(rows):
        moving = row["command_event_id"] is not None and row["desired_speed"] is not None and row["desired_speed"] > 0
        if row["command_changed"] or not moving:
            previous.clear()
            limb = frequency = distance = None
        if moving:
            for label in landings.get(index, []):
                if label in previous:
                    first = rows[previous[label]]
                    limb = label
                    frequency = 1 / ((index - previous[label]) * dt)
                    distance = None
                    if row["drift_m"] is not None and first["drift_m"] is not None:
                        distance = math.hypot(
                            row["drift_x_m"] - first["drift_x_m"], row["drift_y_m"] - first["drift_y_m"]
                        )
                previous[label] = index
        row.update(stride_limb=limb, stride_hz=frequency, stride_m=distance)


def dashboard_rows(
    stage: str, stance: list[dict[str, float]], dt: float, origin: tuple[float, float]
) -> list[dict[str, Any]]:
    """Reduce this replay's stance rows to a rectangular table on the control clock.

    Frame zero is the first post-step image. Planar drift is measured from
    reset, headings are world yaw from +X toward +Y and errors are signed
    target minus actual. Unavailable measurements stay blank in the CSV.
    """
    if stage not in {"hold", "locomote", "follow_direction"}:
        raise ValueError(f"Unsupported replay stage {stage!r}")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("A replay needs a positive finite control timestep")
    floor_keys = sorted({key for pose in stance for key in pose if key.endswith(("_floor_down", "_floor_force_n"))})
    rows: list[dict[str, Any]] = []
    for i, pose in enumerate(stance):
        time_s = (i + 1) * dt
        if pose.get("step") != i + 1 or not math.isclose(pose.get("time_s", time_s), time_s):
            raise ValueError("Replay and stance rows are out of sync")
        x, y = _value(pose, "root_x"), _value(pose, "root_y")
        dx = x - origin[0] if x is not None and math.isfinite(origin[0]) else None
        dy = y - origin[1] if y is not None and math.isfinite(origin[1]) else None
        row = {
            "frame_index": i,
            "step": i + 1,
            "time_s": time_s,
            "terminated": bool(pose["terminated"]) if "terminated" in pose else None,
            "truncated": bool(pose["truncated"]) if "truncated" in pose else None,
            "root_clearance": _value(pose, "root_clearance"),
            "root_pitch_deg": _value(pose, "root_pitch_deg"),
            "root_euler_roll_deg": _value(pose, "root_euler_roll_deg"),
            "drift_x_m": dx,
            "drift_y_m": dy,
            "drift_m": math.hypot(dx, dy) if dx is not None and dy is not None else None,
            **{key: _value(pose, key) for key in floor_keys},
        }
        if stage != "hold":
            row.update(_command(pose, time_s, rows[-1]["command_event_id"] if rows else None))
        rows.append(row)
    if stage != "hold":
        _add_strides(rows, dt, floor_keys)
    return rows
