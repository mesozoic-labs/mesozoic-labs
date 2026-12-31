"""Annotate one Recover replay from its own physics steps and the stage's frozen judge.

The default, side and front recordings remain clean. Decode the default view once
after scoring so the annotated view can include a synchronized timeline without
a second simulation or keeping a whole episode of RGB frames in memory.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from .curriculum.gate_resolver import require_gate_resolution, validate_current_recovery_judge
from .curriculum.recovery_gate import episode_recovery_success
from .episode_outcome import survived_horizon
from .file_io import atomic_write_csv, sha256_file
from .gait import events as gait
from .gait.constants import DEBOUNCE_S
from .model_id import ModelId
from .recovery_evaluation import RecoveryBinding
from .recovery_telemetry import RecoveryTrace
from .task_fingerprint import stage_task_fingerprint

if TYPE_CHECKING:
    from .recovery_locations import LocationPush

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ForceFrame:
    """One native diagnostic view, compressed while the rest of the episode runs."""

    origin: tuple[float, float, float]
    tip: tuple[float, float, float]
    png: bytes = field(repr=False)


@dataclass(frozen=True)
class _LocationSample:
    """Last integrated world point and torque, body-local lever arm, and post-step root angles."""

    origin: tuple[float, float, float]
    fields: dict[str, Any]

    @classmethod
    def capture(cls, env: Any, push: LocationPush) -> _LocationSample:
        from .gait.stance_track import yaw_pitch_roll
        from .heading_observation import root_quaternion

        yaw, pitch, roll = np.degrees(yaw_pitch_roll(root_quaternion(env.data.qpos))[0])
        # Copy the step's applied values now. Do not reconstruct the application
        # point from the next pose or rely on a later successful render.
        x, y, z = push.origin_m
        return cls(
            (float(x), float(y), float(z)),
            {
                "diagnostic_only": True,
                "body_name": push.body_name,
                **{f"offset_{axis}_m": float(v) for axis, v in zip("xyz", push.offset_m, strict=True)},
                **{f"torque_{axis}_nm": float(v) for axis, v in zip("xyz", push.torque_nm, strict=True)},
                "torque_nm": math.hypot(*push.torque_nm),
                "root_pitch_deg": float(pitch),
                "root_yaw_deg": float(yaw),
                "root_roll_deg": float(roll),
            },
        )


@dataclass
class RecoveryReplay:
    trace: RecoveryTrace
    seed: int
    role: str
    identity: Mapping[str, str] = field(default_factory=dict)
    recovery_location: str | None = None
    location_samples: list[_LocationSample] = field(default_factory=list)
    force_arrows: dict[int, _ForceFrame] = field(default_factory=dict)
    _arrow_unavailable: bool = False

    @classmethod
    def from_reset(
        cls,
        env: Any,
        stage_dir: Path,
        model_id: ModelId,
        env_kwargs: dict,
        seed: int,
        label: str | None,
        *,
        checkpoint_path: str | None,
        vecnorm_path: str | None,
        recovery_location: str | None = None,
    ) -> RecoveryReplay:
        """Bind the judge to this exact task. The replay seed has its own push schedule."""
        task = stage_task_fingerprint(model_id, "recover", env_kwargs=env_kwargs)
        resolution = require_gate_resolution(stage_dir, current_task_sha256=task["task_sha256"])
        calibration, _ = validate_current_recovery_judge(resolution, stage_dir=stage_dir, expected_model_id=model_id)
        limits = calibration.safe_set
        height = calibration.height_reference_m
        timing = calibration.thresholds
        trace = RecoveryTrace(
            env,
            safe_set=limits,
            height_reference=height,
            t_recover_steps=timing.t_recover_steps,
            dwell_steps=timing.dwell_steps,
        )
        binding = RecoveryBinding.from_resolution(
            resolution,
            checkpoint_sha256=sha256_file(checkpoint_path) if checkpoint_path else "",
            normalization_sha256=sha256_file(vecnorm_path) if vecnorm_path else "",
        )
        role = (label or "default").removesuffix(f"_seed_{seed}")
        if recovery_location is not None:
            role = role.removesuffix(f"_location_{recovery_location}")
        return cls(trace, seed, role, {**model_id.record(), **asdict(binding)}, recovery_location=recovery_location)

    def capture(self, env: Any, location_push: LocationPush | None = None) -> None:
        """Read the same step the controller just integrated, including zero-force intervals."""
        if self.recovery_location != (location_push.location if location_push is not None else None):
            raise ValueError("Location diagnostics require the corresponding push controller")
        self.trace.capture(env)
        if location_push is not None:
            self.location_samples.append(_LocationSample.capture(env, location_push))

    def capture_force_frame(self, env: Any) -> None:
        """Render a temporary world-space arrow in the current clean camera scene.

        No simulation step, model edit, or camera update. MuJoCo handles lighting,
        perspective and occlusion. Use a fixed physical length per model, sized
        from its default framing, so turning the camera cannot change the vector.
        Force magnitude is reported in newtons.
        """
        sample = self.trace.samples[-1]
        force = math.hypot(sample.force_x_n, sample.force_y_n)
        if self._arrow_unavailable or not math.isfinite(force) or force <= 0:
            return
        try:
            import mujoco
            from PIL import Image

            renderer = env._renderer
            scene = renderer.scene
            count = scene.ngeom
            if count + 2 > scene.maxgeom:
                raise RuntimeError("Insufficient geometry slots in the MuJoCo scene")
            point = self.location_samples[-1].origin if self.recovery_location else env.data.xipos[env._push_root_body]
            origin = np.asarray(point, dtype=np.float64)
            scale = float(env._camera_distance)
            length = 0.27 * scale
            # An arrow starting inside the torso can be completely hidden. The
            # thin vertical stem ties its raised tail to the actual force origin.
            start = origin + np.array([0.0, 0.0, 0.16 * scale])
            tip = start + (length / force) * np.array([sample.force_x_n, sample.force_y_n, 0.0])
            if not np.isfinite(tip).all() or length <= 0:
                return
            for slot, kind, a, b, radius, rgb in (
                (count, mujoco.mjtGeom.mjGEOM_CYLINDER, origin, start, 0.008, (0.36, 0.65, 0.85)),
                (count + 1, mujoco.mjtGeom.mjGEOM_ARROW, start, tip, 0.031, (0.03, 0.43, 1.0)),
            ):
                geom = scene.geoms[slot]
                mujoco.mjv_initGeom(
                    geom, kind, np.zeros(3), a, np.eye(3).ravel(), np.array([*rgb, 1.0], dtype=np.float32)
                )
                mujoco.mjv_connector(geom, kind, radius * length, a, b)
                geom.category = mujoco.mjtCatBit.mjCAT_DECOR
                geom.emission = 0.25
            try:
                scene.ngeom = count + 2
                frame = renderer.render()
            finally:
                scene.ngeom = count
            # Only keep the short force intervals. Reuse the clean video for all
            # other frames when the complete timeline becomes available.
            with BytesIO() as buffer:
                Image.fromarray(frame).save(buffer, format="PNG", compress_level=1)
                self.force_arrows[len(self.trace.samples) - 1] = _ForceFrame(
                    (float(origin[0]), float(origin[1]), float(origin[2])),
                    (float(tip[0]), float(tip[1]), float(tip[2])),
                    buffer.getvalue(),
                )
        except Exception:
            self._arrow_unavailable = True
            logger.warning("MuJoCo force arrow unavailable. Keeping clean frames and telemetry.", exc_info=True)

    def rows(self, stance: Sequence[Mapping[str, float]], termination_reason: str) -> list[dict[str, Any]]:
        """Display the latest push, counting all confirmations even when windows overlap.

        An eligible entry can start ON the deadline. Recovery is visible only
        on the last sample of its uninterrupted dwell, even if that is later.
        The stance CSV numbers steps from 1. Frame and push indices start at 0.
        """
        samples = self.trace.samples
        if self.recovery_location is not None and len(self.location_samples) != len(samples):
            raise ValueError("Location and recovery telemetry are out of sync")
        origin = self.trace.origin
        radius = max(0.01, max(math.dist(origin, (s.x, s.y)) for s in samples))
        events = [event for event in self.trace.events() if event.delivered]
        scored = [event for event in events if event.scored]
        dt = self.trace.dt
        terminated = bool(stance[-1]["terminated"])
        complete = terminated or bool(stance[-1]["truncated"])
        success = episode_recovery_success(
            survived_horizon(len(samples), self.trace.horizon, terminated=terminated),
            [bool(e.recovered) for e in scored],
        )
        contacts = sorted({k for row in stance for k in row if k.endswith("_floor_down")})
        paired = _paired_touchdowns(stance, contacts, dt)
        rows: list[dict[str, Any]] = []
        streak = 0
        anchor = origin
        for i, (sample, pose) in enumerate(zip(samples, stance, strict=True)):
            if int(pose["step"]) != i + 1:
                raise ValueError("Recover telemetry and stance rows are out of sync")
            event = next((e for e in reversed(events) if e.start_step <= i), None)
            confirmed = [e for e in scored if e.recovered and i >= e.recovery_step + self.trace.dwell_steps - 1]
            last = i == len(samples) - 1
            entry_deadline = event.end_step + self.trace.t_recover_steps if event and event.scored else None
            active = event is not None and i < event.end_step
            if event and i == event.start_step and i:
                anchor = (samples[i - 1].x, samples[i - 1].y)
            if event is None or active or not event.scored or sample.violations:
                streak = 0
            else:
                streak += 1
            if event is None:
                phase = "Waiting"
            elif not event.scored:
                phase = "Unscored push"
            elif active:
                phase = "Pushing"
            elif event in confirmed:
                phase = "Recovered"
            elif last and complete and event.failure_reason == "window_cut_short":
                phase = "Interrupted"
            elif entry_deadline is not None and i - streak + 1 > entry_deadline:
                phase = "Dwell broken" if event.failure_reason == "dwell_interrupted" else "Entry missed"
            elif last and complete:
                phase = "Interrupted"
            else:
                phase = "Holding" if streak else "Returning"
            arrow = self.force_arrows.get(i)
            location = self.location_samples[i] if self.recovery_location else None
            point = location.origin if location else arrow.origin if arrow else None
            row = {
                "replay_seed": self.seed,
                "checkpoint_role": self.role,
                **self.identity,
                "frame_index": i,
                "step": i + 1,
                "time_s": (i + 1) * dt,
                "push_index": event.push_index if event else None,
                "push_active": active,
                "partial_push": bool(event and len(samples) < event.end_step),
                "late_push": bool(event and not event.scored),
                "scored": event.scored if event else None,
                "force_x_n": sample.force_x_n,
                "force_y_n": sample.force_y_n,
                "force_arrow_rendered": arrow is not None,
                "force_origin_x_m": point[0] if point else None,
                "force_origin_y_m": point[1] if point else None,
                "force_origin_z_m": point[2] if point else None,
                "arrow_start_z_m": arrow.tip[2] if arrow else None,
                "force_tip_x_m": arrow.tip[0] if arrow else None,
                "force_tip_y_m": arrow.tip[1] if arrow else None,
                "force_tip_z_m": arrow.tip[2] if arrow else None,
                "drift_x_m": sample.x - origin[0],
                "drift_y_m": sample.y - origin[1],
                "drift_radius_m": radius,
                "pre_push_displacement_m": math.dist(anchor, (sample.x, sample.y)) if event else None,
                "paired_touchdown": "|".join(paired.get(i, [])),
                "phase": phase,
                "safe": not sample.violations,
                "violations": "|".join(sample.violations),
                "height_error_m": abs(sample.height - self.trace.height_reference),
                "height_reference_m": self.trace.height_reference,
                **self.trace.safe_set,
                "tilt_rad": sample.tilt,
                "planar_speed_mps": sample.speed,
                "entry_deadline_index": entry_deadline,
                "entry_remaining_s": max(0, entry_deadline - i) * dt if entry_deadline is not None else None,
                "dwell_steps": self.trace.dwell_steps,
                "dwell_progress_steps": self.trace.dwell_steps
                if phase == "Recovered"
                else streak
                if phase == "Holding"
                else 0,
                "scored_pushes": sum(e.start_step <= i for e in scored),
                "confirmed_pushes": len(confirmed),
                "overlapping_window": event.overlap if event else False,
                "push_failure_reason": event.failure_reason
                if event and (phase in ("Dwell broken", "Entry missed", "Unscored push") or last and complete)
                else "",
                "episode_recovered": success if last and complete else None,
                "terminated": bool(pose["terminated"]),
                "truncated": bool(pose["truncated"]),
                "termination_reason": termination_reason if last else "",
                **{key: pose.get(key) for key in contacts},
            }
            if location is not None:
                row.update(location=self.recovery_location, **location.fields)
            rows.append(row)
        return rows

    def publish(
        self,
        video: Path,
        stance: Sequence[Mapping[str, float]],
        termination_reason: str,
        on_progress: Callable[[], None] | None,
    ) -> None:
        import mediapy
        from PIL import Image

        rows = self.rows(stance, termination_reason)
        output = video.with_name(video.stem + "_recovery.mp4")
        atomic_write_csv(output.with_suffix(".csv"), list(rows[0]), rows)
        timeline = _timeline(rows)
        with TemporaryDirectory(dir=video.parent) as staging:
            staged = Path(staging) / output.name
            with (
                mediapy.VideoReader(str(video)) as source,
                mediapy.VideoWriter(
                    str(staged), shape=(656, 960), fps=1 / self.trace.dt, ffmpeg_args=["-threads", "1"]
                ) as writer,
            ):
                for image, row in zip(source, rows, strict=True):
                    if arrow := self.force_arrows.get(row["frame_index"]):
                        with Image.open(BytesIO(arrow.png)) as native:
                            image = np.asarray(native)
                    writer.add_image(_annotate(image, row, timeline, self))
                    if on_progress is not None:
                        on_progress()
            staged.replace(output)


def _paired_touchdowns(stance: Sequence[Mapping[str, float]], contacts: list[str], dt: float) -> dict[int, list[str]]:
    """Match the floor recorder's debounced landing pairs. Never infer an edge across missing data."""
    merge = gait.steps_for(DEBOUNCE_S, dt)
    landings = {
        key.removesuffix("_floor_down"): gait.rising_edges(
            gait.debounce(np.array([pose[key] for pose in stance], dtype=bool), merge)
        )
        for key in contacts
        if all(key in pose for pose in stance)
    }
    paired: dict[int, list[str]] = {}
    for prefix, name in (("", "both"), ("f", "front"), ("r", "rear")):
        if prefix + "l" in landings and prefix + "r" in landings:
            for i, kind in gait.pair_touchdown_events(landings[prefix + "l"], landings[prefix + "r"], merge):
                if kind == gait.BOTH_EVENT:
                    paired.setdefault(i, []).append(name)
    return paired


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


def _timeline(rows: list[dict[str, Any]]):
    """An episode strip on the native control clock, including every delivered pulse."""
    from PIL import Image, ImageDraw

    panel = Image.new("RGB", (960, 176), _BACKGROUND)
    draw = ImageDraw.Draw(panel)
    draw.line((0, 0, 960, 0), fill=_TRACK)
    for label, y in (("Push", 24), ("In bounds", 48)):
        _text(draw, 16, y, label, _SUBTLE, 15)
        draw.rectangle((114, y - 6, 938, y + 6), _TRACK)
    for i, row in enumerate(rows):
        x0, x1 = 114 + int(824 * i / len(rows)), 114 + int(824 * (i + 1) / len(rows))
        if row["push_active"]:
            draw.rectangle((x0, 18, x1, 30), _FORCE)
        if row["safe"]:
            draw.rectangle((x0, 42, x1, 54), _SAFE)
    feet = [k for k in rows[0] if k.endswith("_floor_down")]
    for j, key in enumerate(feet):
        y = 70 + j * 14
        _text(draw, 16, y, key.removesuffix("_floor_down").upper(), _SUBTLE, 12)
        draw.rectangle((114, y - 4, 938, y + 4), _TRACK)
        for i, row in enumerate(rows):
            x = 114 + int(824 * i / len(rows))
            if row[key]:
                draw.rectangle((x, y - 4, 114 + int(824 * (i + 1) / len(rows)), y + 4), _SUBTLE)
    for i, row in enumerate(rows):
        if row["paired_touchdown"]:
            x = 114 + int(824 * (i + 0.5) / len(rows))
            draw.line((x, 63, x, 65 + 14 * len(feet)), _RETURN, width=3)
    if any(r["paired_touchdown"] for r in rows):
        draw.line((46, 66, 46, 82), _RETURN, width=3)
        _text(draw, 52, 74, "Paired", _RETURN, 12)
    _text(draw, 114, 145, "0 s", _SUBTLE, 15)
    _text(draw, 938, 145, f"{rows[-1]['time_s']:.2f} s", _SUBTLE, 15, right=True)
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
    return panel


def _annotate(frame: np.ndarray, row: Mapping[str, Any], timeline, replay: RecoveryReplay) -> np.ndarray:
    """Keep the full camera view. World axes stay fixed regardless of camera yaw."""
    from PIL import Image, ImageDraw

    page = Image.new("RGB", (960, 656), _BACKGROUND)
    page.paste(Image.fromarray(frame), (0, 0))
    page.paste(timeline, (0, 480))
    draw = ImageDraw.Draw(page)
    dt = replay.trace.dt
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
    if replay.recovery_location:
        location = replay.recovery_location.replace("_", " ").upper()
        _text(draw, 660, 26, f"DIAGNOSTIC  /  {location}", _RETURN, 14, bold=True)
        _text(draw, 660, 54, f"{replay.role.capitalize()}  /  seed {replay.seed}", _SUBTLE, 15)
    else:
        _text(draw, 660, 26, f"RECOVER   /   {replay.role.upper()}", _SAFE, 15, bold=True)
        _text(draw, 660, 54, f"Replay seed {replay.seed}", _SUBTLE)
    _text(draw, 940, 54, f"{row['time_s']:.2f} s", right=True)
    draw.line((660, 76, 940, 76), fill=_TRACK)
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
    _text(draw, 940, 201, f"{progress * dt:.2f} / {replay.trace.dwell_steps * dt:.2f} s", right=True)
    draw.rectangle((660, 222, 940, 229), _TRACK)
    if progress:
        draw.rectangle((660, 222, 660 + 280 * progress / replay.trace.dwell_steps, 229), _SAFE)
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
        value = f"{row[column] * factor:.2f} / {replay.trace.safe_set[limit] * factor:.2f} {unit}"
        y = 321 + 24 * i if replay.recovery_location else 328 + 32 * i
        outside = key in row["violations"]
        _text(draw, 660, y, name, _TEXT, 15)
        _text(draw, 940, y, ("!  " if outside else "") + value, _OUTSIDE if outside else _SAFE, 15, right=True)
    if replay.recovery_location:
        _text(draw, 660, 396, f"Pitch {row['root_pitch_deg']:+.2f}°", size=15)
        _text(draw, 940, 396, f"Yaw {row['root_yaw_deg']:+.2f}°", size=15, right=True)
        _text(draw, 660, 420, "Push torque", _SUBTLE, 15)
        _text(draw, 940, 420, f"{row['torque_nm']:.3g} N·m", _FORCE if force else _TEXT, 15, right=True)
    _text(draw, 660, 443, "Floor", _SUBTLE, 15, bold=True)
    contacts = [(k.removesuffix("_floor_down").upper(), v) for k, v in row.items() if k.endswith("_floor_down")]
    for i, (limb, down) in enumerate(contacts):
        x = 731 + 54 * i
        draw.ellipse((x, 437, x + 12, 449), outline=_SUBTLE, fill=_SAFE if down else None)
        _text(draw, x + 16, 443, limb if down is not None else "?", size=14)
    if not contacts:
        _text(draw, 940, 443, "Unavailable", _SUBTLE, 15, right=True)
    cursor = 114 + int(824 * (row["frame_index"] + 0.5) / len(replay.trace.samples))
    draw.line((cursor, 491, cursor, 545 + 14 * len(contacts)), fill=_TEXT, width=3)
    status = "Outside  /  " + row["violations"].replace("|", ", ") if row["violations"] else "Within limits"
    _text(draw, 188, 625, status, _TEXT, 15)
    rgb: np.ndarray = np.asarray(page)
    return rgb
