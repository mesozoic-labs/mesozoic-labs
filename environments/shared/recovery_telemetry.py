"""Observe a pushed trajectory without changing its actions, schedule or certification.

Sample 0 is the observation after the first control interval. Intervals are
half-open throughout. The full schedule includes late and unreached pushes.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .curriculum.recovery_gate import per_push_recovery
from .gait import events
from .gait.constants import DEBOUNCE_S
from .gait.recorder import EpisodeTrace
from .recovery_evaluation import ScheduledPush, posture_sample, posture_violations


@dataclass(frozen=True)
class Sample:
    x: float
    y: float
    height: float
    tilt: float
    speed: float
    foot_forces: tuple[float, ...]
    violations: tuple[str, ...]
    force_x_n: float
    force_y_n: float


@dataclass(frozen=True)
class PushEvent(ScheduledPush):
    push_index: int
    delivered: bool
    scored: bool
    recovered: bool | None
    recovery_step: int
    failure_reason: str
    overlap: bool


@dataclass(frozen=True)
class Response:
    """Empty fields for unreached pushes keep even all-fall exports comparable."""

    motion_end_step: int | None = None
    impulse_ns: float | None = None
    pre_push_drift_m: float | None = None
    displacement_m: float | None = None
    drift_after_confirmation_m: float | None = None
    peak_drift_m: float | None = None
    peak_height_error_m: float | None = None
    peak_tilt_deg: float | None = None
    peak_speed_mps: float | None = None
    min_foot_force_n: float | None = None
    airborne_s: float | None = None
    touchdowns: int | None = None
    paired_landings: int | None = None
    peak_floor_bw: float | None = None
    peak_landing_bw: float | None = None
    blockers: str = ""


class RecoveryTrace:
    """One reset, using the judge's calibrated posture limits and clock."""

    def __init__(
        self,
        env: Any,
        *,
        safe_set: Mapping[str, float],
        height_reference: float,
        t_recover_steps: int,
        dwell_steps: int,
    ) -> None:
        self.safe_set = safe_set
        self.height_reference = height_reference
        self.t_recover_steps = t_recover_steps
        self.dwell_steps = dwell_steps
        self.dt = float(env.dt)
        self.horizon = int(env.max_episode_steps)
        self.origin = (float(env.data.qpos[0]), float(env.data.qpos[1]))
        self.samples: list[Sample] = []
        self.schedule = [
            ScheduledPush(
                int(start), int(start + env._push_duration_steps), float(dx), float(dy), float(env._push_force_n)
            )
            for start, (dx, dy) in zip(env._push_schedule_starts, env._push_schedule_directions, strict=True)
            if start < self.horizon
        ]

    def capture(self, env: Any) -> None:
        posture = posture_sample(env)
        fx, fy = env.data.xfrc_applied[env._push_root_body, :2]
        self.samples.append(
            Sample(
                float(env.data.qpos[0]),
                float(env.data.qpos[1]),
                posture[0],
                posture[1],
                posture[2],
                tuple(env._foot_contact_forces()),
                posture_violations(posture, self.safe_set, self.height_reference),
                float(fx),
                float(fy),
            )
        )

    def events(self) -> list[PushEvent]:
        mask = [not sample.violations for sample in self.samples]
        result = []
        for i, push in enumerate(self.schedule):
            start, end = push.start_step, push.end_step
            delivered = start < len(mask)
            scored = delivered and end + self.dwell_steps <= self.horizon
            recovered, entry = None, -1
            reason = "late" if delivered else "unreached"
            if scored:
                recovered, entry = per_push_recovery(
                    mask, push_end_step=end, t_recover_steps=self.t_recover_steps, dwell_steps=self.dwell_steps
                )
                deadline = end + self.t_recover_steps
                if recovered:
                    reason = ""
                elif len(mask) < deadline + self.dwell_steps:
                    reason = "window_cut_short"
                elif any(mask[end : deadline + 1]):
                    reason = "dwell_interrupted"
                else:
                    reason = "entry_missed"
            # A later push can interrupt the attempt, even during a successful dwell.
            stop = (entry if recovered else end + self.t_recover_steps) + self.dwell_steps
            overlap = i + 1 < len(self.schedule) and self.schedule[i + 1].start_step < min(stop, len(mask))
            result.append(
                PushEvent(
                    **asdict(push),
                    push_index=i,
                    delivered=delivered,
                    scored=scored,
                    recovered=recovered,
                    recovery_step=entry,
                    failure_reason=reason,
                    overlap=overlap,
                )
            )
        return result

    def rows(self, floor: EpisodeTrace) -> list[dict[str, Any]]:
        """Summarize motion up to confirmation, cutoff or the next push, whichever comes first."""
        if floor.length != len(self.samples):
            raise ValueError("Recovery motion and floor traces have different lengths")
        merge = events.steps_for(DEBOUNCE_S, self.dt)
        landings = {
            label: events.rising_edges(events.debounce(events.down_mask(floor.leg_down_frac[:, j]), merge))
            for j, label in enumerate(floor.labels)
        }
        paired = [
            k
            for prefix in ("", "f", "r")
            if prefix + "l" in landings and prefix + "r" in landings
            for k, kind in events.pair_touchdown_events(landings[prefix + "l"], landings[prefix + "r"], merge)
            if kind == events.BOTH_EVENT
        ]
        rows = []
        for event in self.events():
            start, end = event.start_step, event.end_step
            i, entry = event.push_index, event.recovery_step
            angle = math.degrees(math.atan2(event.direction_y, event.direction_x))
            row: dict[str, Any] = {
                **asdict(event),
                "control_dt_s": self.dt,
                "direction_deg": angle,
                "sector": ("+X", "+Y", "-X", "-Y")[int((angle + 45) // 90) % 4],
                "delivered_steps": max(0, min(end, floor.length) - start),
                "partial": event.delivered and end > floor.length,
                "deadline_step": end + self.t_recover_steps,
                "dwell_steps": self.dwell_steps,
                "entry_delay_s": (entry - end) * self.dt if event.recovered else None,
                "confirmed_step": entry + self.dwell_steps - 1 if event.recovered else None,
            }
            rows.append(row)
            if not event.delivered:
                row.update(asdict(Response()))
                continue
            cutoff = (entry if event.recovered else end + self.t_recover_steps) + self.dwell_steps
            next_start = self.schedule[i + 1].start_step if i + 1 < len(self.schedule) else self.horizon
            stop = min(floor.length, cutoff, next_start)
            motion = self.samples[start:stop]
            before = self.samples[start - 1] if start else None
            origin = (before.x, before.y) if before else self.origin
            loads = floor.total_floor_max[start:stop] / floor.body_weight_n
            steps = [int(k) for indices in landings.values() for k in indices if start <= k < stop]
            # Blockers cover the actual judging window, including any overlapping disturbance.
            blockers = Counter(v for sample in self.samples[end:cutoff] for v in sample.violations)
            drift = None
            if event.recovered and cutoff < next_start < floor.length:
                last = self.samples[next_start - 1]
                drift = math.dist((motion[-1].x, motion[-1].y), (last.x, last.y))
            response = Response(
                motion_end_step=stop,
                impulse_ns=sum(math.hypot(s.force_x_n, s.force_y_n) for s in self.samples[start:end]) * self.dt,
                pre_push_drift_m=math.dist(self.origin, origin),
                displacement_m=math.dist(origin, (motion[-1].x, motion[-1].y)),
                drift_after_confirmation_m=drift,
                peak_drift_m=max(math.dist(origin, (s.x, s.y)) for s in motion),
                peak_height_error_m=max(abs(s.height - self.height_reference) for s in motion),
                peak_tilt_deg=math.degrees(max(s.tilt for s in motion)),
                peak_speed_mps=max(s.speed for s in motion),
                min_foot_force_n=float(min(min(s.foot_forces) for s in motion)),
                airborne_s=float(floor.feet_airborne_substeps[start:stop].sum()) * self.dt / floor.frame_skip,
                touchdowns=len(steps),
                paired_landings=sum(start <= k < stop for k in paired),
                peak_floor_bw=float(max(loads)),
                peak_landing_bw=max((float(loads[k - start]) for k in steps), default=None),
                blockers=" ".join(f"{key}={count}" for key, count in blockers.most_common()),
            )
            row.update(asdict(response))
        return rows
