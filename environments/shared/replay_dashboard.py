"""One dashboard per land replay, built after the clean cameras finish.

The video and its frame table share one control clock. The only alternate
camera frames are Recover's native force arrows, captured during that step.
No model is reloaded and no episode is run again here.
"""

from __future__ import annotations

import math
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Mapping

import numpy as np

from .file_io import atomic_write_csv
from .model_id import ModelId
from .replay_settings import REPLAY_FFMPEG_ARGS
from .species_names import model_display_name
from .stage_manifest import stage_display_name

_BACKGROUND, _TRACK = "#0e212a", "#314650"
_TEXT, _SUBTLE = "#f4faf9", "#b1c9ce"
_SAFE, _OUTSIDE, _FORCE, _RETURN = "#52deaa", "#ff807b", "#67c2ff", "#ffd177"


@lru_cache(maxsize=8)
def _font(size: int, bold: bool):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _text(draw, x, y, value, color=_TEXT, size=16, *, bold=False, right=False):
    draw.text((x, y), value, fill=color, font=_font(size, bold), anchor="rm" if right else "lm")


def _recovery_panel(draw, row: Mapping[str, Any], dt: float) -> None:
    color = {
        "Recovered": _SAFE,
        "Holding": _RETURN,
        "Returning": _RETURN,
        "Dwell broken": _OUTSIDE,
        "Entry missed": _OUTSIDE,
        "Interrupted": _OUTSIDE,
    }.get(row["phase"], _TEXT)
    if row["push_active"]:
        color = _FORCE
    _text(draw, 660, 98, row["phase"], color, 20, bold=True)
    number = row["push_index"]
    fx, fy = row["force_x_n"], row["force_y_n"]
    force = math.hypot(fx, fy)
    value = f"{force:,.0f}" if force >= 100 else f"{force:.2f}"
    _text(
        draw,
        660,
        123,
        f"Push {number + 1}   /   {value} N" if number is not None else "No push yet",
        _FORCE if force else _SUBTLE,
    )
    # Ground plane, +Y up. White dot is displacement from the reset cross;
    # keep its scale fixed over the episode. A blue point marks force direction even when the body hides the arrow.
    cx, cy = 884, 136
    draw.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), outline=_TRACK, width=2)
    draw.line((cx - 33, cy, cx + 33, cy), fill=_TRACK)
    draw.line((cx, cy - 33, cx, cy + 33), fill=_TRACK)
    _text(draw, cx + 36, cy, "+X", _SUBTLE, 13)
    _text(draw, cx - 10, cy - 44, "+Y", _SUBTLE, 13)
    dx, dy = row["drift_x_m"], row["drift_y_m"]
    if math.isfinite(dx) and math.isfinite(dy):
        scale = 30 / row["drift_radius_m"]
        x, y = cx + dx * scale, cy - dy * scale
        draw.line((cx, cy, x, y), fill=_TEXT, width=2)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=_TEXT)
        draw.ellipse((660, 142, 666, 148), fill=_TEXT)
        _text(draw, 674, 145, f"Drift  {100 * math.hypot(dx, dy):.2f} cm", size=15)
    if row["pre_push_displacement_m"] is not None:
        _text(draw, 660, 167, f"Since push  {100 * row['pre_push_displacement_m']:.2f} cm", size=15)
    if force > 0:
        x, y = cx + 32 * fx / force, cy - 32 * fy / force
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=_FORCE, outline=_BACKGROUND)
    progress = row["dwell_progress_steps"]
    _text(draw, 660, 201, "Safe dwell", _SUBTLE)
    _text(draw, 940, 201, f"{progress * dt:.2f} / {row['dwell_steps'] * dt:.2f} s", right=True)
    draw.rectangle((660, 222, 940, 229), _TRACK)
    if progress:
        draw.rectangle((660, 222, 660 + 280 * progress / row["dwell_steps"], 229), _SAFE)
    remaining = row["entry_remaining_s"]
    if row["late_push"] or row["partial_push"]:
        warning = (
            "Late + partial"
            if row["late_push"] and row["partial_push"]
            else "Late push"
            if row["late_push"]
            else "Partial push"
        )
        _text(draw, 660, 251, warning, _RETURN, 15)
    elif remaining is not None and row["phase"] != "Recovered":
        _text(draw, 660, 251, f"Entry left  {remaining:.2f} s", _SUBTLE, 15)
    _text(draw, 940, 251, f"{row['confirmed_pushes']}/{row['scored_pushes']} recovered", right=True, size=15)
    draw.line((660, 274, 940, 274), fill=_TRACK)
    _text(draw, 660, 296, "Posture", _SUBTLE, 15, bold=True)
    _text(draw, 940, 296, "Value / limit", _SUBTLE, 15, right=True)
    for i, (name, key, column, limit, factor, unit) in enumerate(
        (
            ("Height error", "height", "height_error_m", "height_error_max_m", 100, "cm"),
            ("Tilt", "tilt", "tilt_rad", "tilt_max_rad", 180 / math.pi, "deg"),
            ("Speed", "speed", "planar_speed_mps", "planar_speed_max_mps", 1, "m/s"),
        )
    ):
        value = f"{row[column] * factor:.2f} / {row[limit] * factor:.2f} {unit}"
        y = 321 + 24 * i if row.get("location") else 328 + 32 * i
        outside = key in row["violations"]
        _text(draw, 660, y, name, _TEXT, 15)
        _text(draw, 940, y, ("!  " if outside else "") + value, _OUTSIDE if outside else _SAFE, 15, right=True)
    if row.get("location"):
        _text(draw, 660, 396, f"Pitch {row['root_pitch_deg']:+.2f}°", size=15)
        _text(draw, 940, 396, f"Yaw {row['root_yaw_deg']:+.2f}°", size=15, right=True)
        _text(draw, 660, 420, "Push torque", _SUBTLE, 15)
        _text(draw, 940, 420, f"{row['torque_nm']:.3g} N·m", _FORCE if force else _TEXT, 15, right=True)
    status = "Outside  /  " + row["violations"].replace("|", ", ") if row["violations"] else "Within limits"
    _text(draw, 188, 625, status, _TEXT, 15)


def _recovery_tracks(draw, rows):
    for label, y in (("Push", 24), ("In bounds", 48)):
        _text(draw, 16, y, label, _SUBTLE, 15)
        draw.rectangle((114, y - 6, 938, y + 6), _TRACK)
    for i, row in enumerate(rows):
        x0, x1 = 114 + int(824 * i / len(rows)), 114 + int(824 * (i + 1) / len(rows))
        if row["push_active"]:
            draw.rectangle((x0, 18, x1, 30), _FORCE)
        if row["safe"]:
            draw.rectangle((x0, 42, x1, 54), _SAFE)
    # The final frame lasts only 10–20 ms. Keep the whole episode outcome
    # beside its timeline, independent of the most recent shove's status.
    last = rows[-1]
    outcome = last["episode_recovered"]
    result = "Partial replay" if outcome is None else "Episode recovered" if outcome else "Episode failed"
    if last["termination_reason"]:
        result += "  /  " + last["termination_reason"].replace("_", " ")
    _text(
        draw,
        839,
        145,
        result,
        _SUBTLE if outcome is None else _SAFE if outcome else _OUTSIDE,
        15,
        bold=True,
        right=True,
    )


def _timeline(stage: str, rows: list[dict[str, Any]], feet: list[str]):
    """Draw the full episode once. Each frame adds a cursor at the sample midpoint."""
    from PIL import Image, ImageDraw

    panel = Image.new("RGB", (960, 176), _BACKGROUND)
    draw = ImageDraw.Draw(panel)
    draw.line((0, 0, 960, 0), fill=_TRACK)
    if stage == "recover":
        _recovery_tracks(draw, rows)
    else:
        _trace(draw, rows, stage)
        last = rows[-1]
        outcome = "Terminated" if last["terminated"] else "Time limit" if last["truncated"] else "Partial replay"
        reason = last["termination_reason"]
        if reason:
            outcome += "  /  " + reason.replace("_", " ")
        _text(draw, 839, 145, outcome, _SUBTLE, 15, right=True)
        _text(draw, 188, 145, model_display_name(ModelId.from_record(last)), _TEXT, 15, bold=True)
    for j, key in enumerate(feet):
        y = 70 + j * 14
        _text(draw, 16, y, key.removesuffix("_floor_down").upper(), _SUBTLE, 12)
        draw.rectangle((114, y - 4, 938, y + 4), _TRACK)
        for i, row in enumerate(rows):
            x = 114 + int(824 * i / len(rows))
            if row.get(key):
                draw.rectangle((x, y - 4, 114 + int(824 * (i + 1) / len(rows)), y + 4), _SUBTLE)
    for i, row in enumerate(rows):
        if row.get("paired_touchdown"):
            x = 114 + int(824 * (i + 0.5) / len(rows))
            draw.line((x, 63, x, 65 + 14 * len(feet)), _RETURN, width=3)
    if any(r.get("paired_touchdown") for r in rows):
        draw.line((46, 66, 46, 82), _RETURN, width=3)
        _text(draw, 52, 74, "Paired", _RETURN, 12)
    _text(draw, 114, 145, "0 s", _SUBTLE, 15)
    _text(draw, 938, 145, f"{rows[-1]['time_s']:.2f} s", _SUBTLE, 15, right=True)
    return panel


def _header(draw, row, stage):
    role, seed = row["checkpoint_role"], row["replay_seed"]
    if row.get("location"):
        location = row["location"].replace("_", " ").upper()
        _text(draw, 660, 26, f"DIAGNOSTIC  /  {location}", _RETURN, 14, bold=True)
        _text(draw, 660, 54, f"{role.capitalize()}  /  seed {seed}", _SUBTLE, 15)
    else:
        _text(draw, 660, 26, stage_display_name(stage).upper(), _SAFE, 15, bold=True)
        _text(draw, 940, 26, role.upper(), _SUBTLE, 14, bold=True, right=True)
        _text(draw, 660, 54, f"Replay seed {seed}", _SUBTLE)
    _text(draw, 940, 54, f"{row['time_s']:.2f} s", right=True)
    draw.line((660, 76, 940, 76), fill=_TRACK)


def _floor(draw, row, feet, count):
    _text(draw, 660, 443, "Floor", _SUBTLE, 15, bold=True)
    for i, key in enumerate(feet):
        limb, down = key.removesuffix("_floor_down").upper(), row.get(key)
        x = 731 + 54 * i
        draw.ellipse((x, 437, x + 12, 449), outline=_SUBTLE, fill=_SAFE if down else None)
        _text(draw, x + 16, 443, limb if down is not None else "?", size=14)
    if not feet:
        _text(draw, 940, 443, "Unavailable", _SUBTLE, 15, right=True)
    cursor = 114 + int(824 * (row["frame_index"] + 0.5) / count)
    draw.line((cursor, 491, cursor, 545 + 14 * len(feet)), fill=_TEXT, width=3)


def _trace(draw, rows, stage):
    """One scale across the whole clip, with gaps for missing readings."""
    hold = stage == "hold"
    series = [("drift_m", _SAFE)] if hold else [("desired_speed", _FORCE), ("actual_speed", _SAFE)]
    peak = max((r[k] for r in rows for k, _ in series if r[k] is not None), default=None)
    _text(draw, 16, 21, "Drift" if hold else "Speed", _TEXT, 15, bold=True)
    if peak is None:
        _text(draw, 114, 34, "Unavailable", _SUBTLE, 15)
        return
    scale = max(peak, 0.001 if hold else 0.01)
    _text(draw, 16, 44, f"0–{100 * scale:.2f} cm" if hold else f"0–{scale:.2f} m/s", _SUBTLE, 12)
    for y in (14, 35, 56):
        draw.line((114, y, 938, y), _TRACK)
    for key, color in series:
        previous = None
        for i, row in enumerate(rows):
            x = 114 + 824 * (i + 0.5) / len(rows)
            value = row[key]
            point = None if value is None else (x, 56 - 42 * value / scale)
            if key == "desired_speed":
                # Commands are held for a full control interval, including stops.
                left = 114 + 824 * i / len(rows)
                if point is not None:
                    draw.line((left, point[1], left + 824 / len(rows), point[1]), color, width=2)
                if row["command_changed"]:
                    draw.line((left, 9, left, 59), _RETURN, width=2)
            elif point is not None:
                draw.line([previous or point, point], color, width=2)
            previous = point


def _measure(value, unit, *, factor=1.0, digits=2):
    return "—" if value is None else f"{value * factor:z.{digits}f}{unit}"


def _reading(draw, y, label, value):
    _text(draw, 660, y, label, _SUBTLE, 15)
    _text(draw, 940, y, value, right=True)


def _hold_panel(draw, row, peak_force):
    _text(draw, 660, 106, "Drift from reset", _SUBTLE, 15)
    _text(draw, 660, 139, _measure(row["drift_m"], " cm", factor=100), _SAFE, 23, bold=True)
    _text(draw, 660, 176, "Overhead path", _SUBTLE, 13)
    draw.line((660, 208, 940, 208), _TRACK)
    _reading(draw, 231, "Root height", _measure(row["root_clearance"], " m", digits=3))
    _reading(draw, 257, "Pitch", _measure(row["root_pitch_deg"], "°"))
    _reading(draw, 283, "Roll", _measure(row["root_euler_roll_deg"], "°"))
    _text(draw, 660, 316, "Floor load", _SUBTLE, 15, bold=True)
    loads = [(k.removesuffix("_floor_force_n").upper(), v) for k, v in row.items() if k.endswith("_floor_force_n")]
    if not loads:
        _text(draw, 940, 316, "Unavailable", _SUBTLE, 15, right=True)
    for index, (limb, force) in enumerate(loads):
        y = 342 + 22 * index
        _text(draw, 660, y, limb, size=14)
        draw.rectangle((697, y - 3, 838, y + 3), _TRACK)
        if force is not None and force > 0:
            draw.rectangle((697, y - 3, 697 + 141 * force / peak_force, y + 3), _SAFE)
        _text(draw, 940, y, _measure(force, " N", digits=1), size=14, right=True)


def _command_panel(draw, row, stage):
    # World yaw, with +X to the right and +Y at the top of the compass.
    cx, cy = 887, 151
    draw.ellipse((cx - 38, cy - 38, cx + 38, cy + 38), outline=_TRACK, width=2)
    draw.line((cx - 37, cy, cx + 37, cy), _TRACK)
    draw.line((cx, cy - 37, cx, cy + 37), _TRACK)
    _text(draw, cx - 10, cy - 50, "+Y", _SUBTLE, 12)
    for i, (key, label, color) in enumerate((("desired", "Target", _FORCE), ("actual", "Actual", _SAFE))):
        y = 101 + 57 * i
        speed, heading = row[key + "_speed"], row[key + "_heading_deg"]
        _text(draw, 660, y, label, color, 15, bold=True)
        value = "Stop" if key == "desired" and speed == 0 else _measure(speed, " m/s")
        _text(draw, 660, y + 24, value, _TEXT, 16)
        _text(draw, 831, y + 24, _measure(heading, "°", digits=1), color, 15, right=True)
        if heading is not None:
            angle = math.radians(heading)
            length = 38 - 10 * i
            x, y = cx + length * math.cos(angle), cy - length * math.sin(angle)
            draw.line((cx, cy, x, y), color, width=3)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    _reading(draw, 219, "Heading error", _measure(row["heading_error_deg"], "°", digits=1))
    draw.line((660, 245, 940, 245), _TRACK)
    if stage == "locomote":
        limb = (row["stride_limb"] or "").upper()
        _text(draw, 660, 276, f"Last stride  {limb}", _SUBTLE, 15, bold=True)
        _reading(draw, 309, "Root travel", _measure(row["stride_m"], " m"))
        _reading(draw, 341, "Stride rate", _measure(row["stride_hz"], " Hz"))
        _reading(draw, 385, "Time on target", _measure(row["tracking_dwell_s"], " s"))
    else:
        event = row["command_event_id"]
        _text(draw, 660, 277, "Command " + ("—" if event is None else str(event + 1)), _RETURN, 16, bold=True)
        _text(draw, 660, 307, _measure(row["command_elapsed_s"], " s elapsed"), size=15)
        _text(draw, 660, 346, "Time on target", _SUBTLE, 15)
        _text(draw, 660, 375, _measure(row["tracking_dwell_s"], " s"), size=18, bold=True)
        _text(draw, 899, 396, "Path", _SUBTLE, 13, right=True)


def _path(rows):
    """Accumulate the root trail at a fixed world scale. Do not join gaps."""
    from PIL import Image, ImageDraw

    radius = max(0.001, max((row["drift_m"] or 0 for row in rows), default=0))
    trail = Image.new("RGB", (100, 100), _BACKGROUND)
    draw = ImageDraw.Draw(trail)
    draw.line((0, 50, 99, 50), _TRACK)
    draw.line((50, 0, 50, 99), _TRACK)
    draw.ellipse((47, 47, 53, 53), outline=_SUBTLE)
    previous: tuple[int, int] | None = (50, 50)
    for row in rows:
        if row["drift_m"] is None:
            previous = None
            yield None
            continue
        x = 50 + round(45 * row["drift_x_m"] / radius)
        y = 50 - round(45 * row["drift_y_m"] / radius)
        if previous is not None:
            draw.line([previous, (x, y)], _SAFE, width=2)
        previous = (x, y)
        plot = trail.copy()
        ImageDraw.Draw(plot).ellipse((x - 3, y - 3, x + 3, y + 3), fill=_TEXT)
        yield plot


def publish_dashboard(
    video: Path,
    stage: str,
    rows: list[dict[str, Any]],
    dt: float,
    on_progress: Callable[[], None] | None,
    *,
    force_frames: Mapping[int, bytes] | None = None,
) -> None:
    """Decode once, streaming the dashboard to a temporary file until every frame matches."""
    import mediapy
    from PIL import Image, ImageDraw, ImageOps

    suffix = "_recovery" if stage == "recover" else "_dashboard"
    output = video.with_name(video.stem + suffix + ".mp4")
    feet = [key for key in rows[0] if key.endswith("_floor_down")]
    timeline = _timeline(stage, rows, feet)
    trail = _path(rows) if stage in ("hold", "follow_direction") else None
    peak_force = 0.0
    if stage == "hold":
        peak_force = max((v or 0 for row in rows for k, v in row.items() if k.endswith("_floor_force_n")), default=0)
    with TemporaryDirectory(dir=video.parent) as staging:
        staged = Path(staging) / output.name
        with (
            mediapy.VideoReader(str(video)) as source,
            mediapy.VideoWriter(str(staged), shape=(656, 960), fps=1 / dt, ffmpeg_args=REPLAY_FFMPEG_ARGS) as writer,
        ):
            for image, row in zip(source, rows, strict=True):
                if force_frames and (png := force_frames.get(row["frame_index"])):
                    with Image.open(BytesIO(png)) as native:
                        image = np.asarray(native)
                page = Image.new("RGB", (960, 656), _BACKGROUND)
                camera = Image.fromarray(image)
                if camera.size != (640, 480):
                    camera = ImageOps.pad(camera, (640, 480), color=_BACKGROUND)
                page.paste(camera)
                page.paste(timeline, (0, 480))
                draw = ImageDraw.Draw(page)
                _header(draw, row, stage)
                if stage == "recover":
                    _recovery_panel(draw, row, dt)
                elif stage == "hold":
                    _hold_panel(draw, row, peak_force)
                else:
                    _command_panel(draw, row, stage)
                if trail is not None and (plot := next(trail)) is not None:
                    page.paste(plot, (832, 92 if stage == "hold" else 275))
                _floor(draw, row, feet, len(rows))
                writer.add_image(np.asarray(page))
                if on_progress is not None:
                    on_progress()
        atomic_write_csv(staged.with_suffix(".csv"), list(rows[0]), rows)
        staged.replace(output)
        staged.with_suffix(".csv").replace(output.with_suffix(".csv"))
