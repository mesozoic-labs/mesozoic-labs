"""Run one matched Follow condition. Discard each trace once its measurements are copied."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..behavior_evaluation import command_event_counts, summarize_episode
from ..command_tracking_panel import CommandPanelPlan, roll_command_panel
from ..curriculum.command_tracking_gate import (
    CommandTrackingEpisode,
    FollowThresholds,
    classify_follow_episode,
    reason_key,
    sample_in_tolerance,
    thresholds_from_curriculum,
)
from ..plant_contract import PlantIdentity
from ..result_bundle import canonical_json_sha256
from ..robot_eval import robot_load_report
from ..species_registry import env_class
from .robustness_physics import configure_physics, physics_draw


def guide_action(identity: PlantIdentity, config: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Same fixed, full-stride input as the continuous robot load replay."""
    cls = env_class(identity.model_id)
    action = getattr(cls, "initial_action_bias", lambda _kwargs: None)(config["env_kwargs"])
    implementation = getattr(cls, "GUIDE_IMPLEMENTATION", None)
    if action is None or not implementation:
        raise ValueError("The guide needs a guided walking stage")
    return np.asarray(action, dtype=np.float32), implementation


def _exposure(
    ep: CommandTrackingEpisode, rows: list[dict[str, Any]], planned: list[dict[str, Any]], heading: float
) -> dict[str, Any]:
    """Keep observed exposures separate from the scorer's planned events after a fall."""
    by_id = {event["event_id"]: event for event in planned}
    for row in rows:
        event = by_id.get(row["command_event_id"])
        if not event or any(row[key] != event[key] for key in ("desired_speed", "desired_heading")):
            raise ValueError(f"Seed {ep.seed} deviated from its command schedule")
    measured = summarize_episode(
        [dict(row, tracking_in_tolerance=sample_in_tolerance(row, ep.measurement)) for row in rows],
        ep.dt,
        planned_events=planned,
        horizon_steps=ep.horizon,
        initial_heading=heading,
        yaw_rate_max=ep.measurement.yaw_rate_max,
        window_fill_s=ep.measurement.tracking_window_s,
    )
    events = [event for event in measured["events"] if event["observed_steps"]]
    counts = command_event_counts(events)
    restarts = [
        event
        for last, event in zip(events, events[1:])
        if not last["heading_active"] and event["heading_active"] and event["eligible"]
    ]
    return {
        "stop_exposed": counts["eligible_stop_event_count"] > 0,
        "turn_exposed": counts["eligible_turn_event_count"] > 0,
        "observed_restarts": len(restarts),
        "settled_restarts": sum(event["settled"] for event in restarts),
    }


class _Condition:
    def __init__(
        self,
        identity: PlantIdentity,
        name: str,
        change: dict[str, float],
        thresholds: FollowThresholds,
        kwargs: dict[str, Any],
    ):
        self.kwargs = kwargs
        self.identity = identity
        self.name = name
        self.change = change
        self.thresholds = thresholds
        self.rows: list[dict[str, Any]] = []
        self.draws: list[dict[str, Any]] = []

    def configure(self, env: Any, recorder: Any) -> None:
        # One disposable environment per condition, restoring the original model at each reset.
        self.offsets = configure_physics(env, self.identity.model_id, self.kwargs, self.change)
        recorder.record_actuators()

    def observe(
        self,
        env: Any,
        episode: CommandTrackingEpisode,
        trace: Any,
        initial_heading: float,
        planned: list[dict[str, Any]],
        rows: list[dict[str, Any]],
    ) -> None:
        ep = episode
        if ep.termination_reason == "nonfinite_state" or not all(
            np.isfinite(x).all() for x in (trace.actuator_force_substep, trace.actuator_velocity_substep)
        ):
            raise ValueError(f"Nonfinite physics at seed {ep.seed}")
        settings = physics_draw(env, self.change, self.offsets)
        key = {"condition": self.name, "seed": ep.seed, "schedule_sha256": canonical_json_sha256(planned)}
        self.draws.append({**key, **settings, "commands": planned})
        drives, loads, torques = [], {}, {}
        if self.identity.embodiment == "robot":
            report = robot_load_report(
                trace, env, self.identity.model_id, 0, physics_revision=self.identity.physics_revision
            )
            drives = report["drives"]
            loads = {
                row["actuator"]: row["rolling_1s_utilization"]
                for row in drives
                if row["rolling_1s_utilization"] is not None
            }
            # Compsognathus has joint torque measurements but no continuous rating
            # at the installed voltage. Never substitute simulated caps for ratings.
            torques = {
                row["actuator"]: row["rolling_1s_rms_nm"] for row in drives if row["rolling_1s_rms_nm"] is not None
            }
            rated = sum(row["continuous_nm"] is not None for row in drives)
            if ep.length * ep.dt >= 1 and (len(torques) != self.identity.nu or len(loads) != rated):
                raise ValueError(f"Incomplete one-second load measurements at seed {ep.seed}")
        failures = classify_follow_episode(ep, self.thresholds, require_stop=True, require_turn=True)
        record = ep.as_dict()
        gait = record["gait_metrics"]
        self.rows.append(
            {
                **key,
                "success": not failures,
                "failures": [reason_key(reason) for reason in failures],
                "survived": ep.survived,
                "fell": ep.fall,
                "steps": ep.length,
                "elapsed_s": ep.length * ep.dt,
                "termination_reason": ep.termination_reason or ("time_limit" if ep.survived else "terminated"),
                "tracking_fraction": ep.tracking_fraction,
                "eligible_events": ep.eligible_events,
                "settled_events": ep.settled_events,
                "eligible_turns": ep.eligible_turns,
                "settled_turns": ep.settled_turns,
                "eligible_stops": ep.eligible_stops,
                "settled_stops": ep.settled_stops,
                **_exposure(ep, rows, planned, initial_heading),
                "mean_speed_along_heading_mps": record["mean_speed_along_heading_mps"],
                "min_pair_alternation_index": gait["pair_alternation_index"],
                "stance_slip_speed_mps": gait["stance_slip_speed_mps"],
                "lead_swaps_per_stride": gait["lead_swaps_per_stride"],
                "min_limb_duty": gait["min_limb_duty"],
                "flight_fraction": gait["flight_fraction"],
                "peak_1s_rms_nm": max(torques.values(), default=None),
                "peak_1s_rms_drive": max(torques, key=torques.__getitem__, default=None),
                "peak_1s_load_ratio": max(loads.values(), default=None),
                "peak_1s_drive": max(loads, key=loads.__getitem__, default=None),
                "over_rating_drives": sorted(name for name, ratio in loads.items() if ratio > 1.0),
                "any_drive_near_limit_ms": drives[0]["any_near_limit_ms"] if drives else None,
                **{
                    k: settings[k]
                    for k in ("friction", "mass_scale", "delay_ms", "payload_kg", "total_mass_kg", "joint_zero_deg")
                },
            }
        )


def roll_condition(
    identity: PlantIdentity,
    config: dict[str, Any],
    plan: CommandPanelPlan,
    name: str,
    change: dict[str, float],
    predict: Callable[[np.ndarray], Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """None selects the guide. Never mark an evaluation environment as a training worker."""
    thresholds = thresholds_from_curriculum(config["curriculum_kwargs"])
    if not isinstance(thresholds, FollowThresholds):
        raise ValueError("A Follow Direction stage is required")
    if predict is None:
        action, _ = guide_action(identity, config)

        def predict(_obs: np.ndarray) -> np.ndarray:
            return action

    diagnostic = _Condition(identity, name, change, thresholds, config["env_kwargs"])
    roll_command_panel(
        identity.model_id,
        config,
        predict=predict,
        plan=plan,
        thresholds=thresholds,
        plant_identity=identity,
        diagnostics=diagnostic,
    )
    return diagnostic.rows, diagnostic.draws
