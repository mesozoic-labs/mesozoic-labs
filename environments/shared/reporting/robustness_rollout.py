"""Run one matched Follow condition. Discard each trace once its measurements are copied."""

from __future__ import annotations

import math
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
from ..episode_physics import animal_bodies, payload_body
from ..plant_contract import PlantIdentity
from ..result_bundle.hashing import canonical_json_sha256
from ..robot_eval import robot_load_report
from ..species_registry import env_class
from .robot_load_replay import add_replay_payload


def guide_action(identity: PlantIdentity, config: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Same fixed, full-stride input as the continuous robot load replay."""
    cls = env_class(identity.model_id)
    action = getattr(cls, "initial_action_bias", lambda _kwargs: None)(config["env_kwargs"])
    implementation = getattr(cls, "GUIDE_IMPLEMENTATION", None)
    if action is None or not implementation:
        raise ValueError("The guide needs a guided walking stage")
    return np.asarray(action, dtype=np.float32), implementation


def _draw(env: Any, change: dict[str, float]) -> dict[str, Any]:
    """Validate what actually reached MuJoCo, including the post-randomization payload."""
    factors = env.episode_physics_factors
    if not factors or env.training_rollouts or factors["total_mass_scale"] != 1 or factors["payload_kg"] != 0:
        raise ValueError("Expected evaluation physics with no training mass or payload draws")
    model = env.model
    geoms = np.union1d(env._static_floor_geoms(), env._randomized_friction_geoms())
    friction = factors["friction"]
    if friction != change.get("friction", friction) or not np.all(model.geom_friction[geoms, 0] == friction):
        raise ValueError("Floor or sole friction differs from the requested coefficient")
    delay = env.actuation_delay_steps
    if delay is None:
        raise ValueError("The guided replay requires a delay queue")
    delay_ms = delay * float(model.opt.timestep) * 1000
    if not math.isclose(delay_ms, change.get("delay_ms", delay_ms), abs_tol=1e-9):
        raise ValueError("Actuation delay differs from the requested delay")

    bodies, body = animal_bodies(model), payload_body(model)
    with env.nominal_physics():
        mass = model.body_mass[bodies] * factors["body_mass_scale"]
        inertia = model.body_inertia[bodies] * factors["body_mass_scale"][:, None]
    index = int(np.flatnonzero(bodies == body)[0])
    kg = change.get("payload_kg", 0.0)
    inertia[index] *= (mass[index] + kg) / mass[index]
    mass[index] += kg
    if not (
        np.allclose(model.body_mass[bodies], mass, rtol=1e-12, atol=1e-12)
        and np.allclose(model.body_inertia[bodies], inertia, rtol=1e-12, atol=1e-12)
        and math.isclose(float(model.body_subtreemass[bodies[0]]), float(mass.sum()), rel_tol=1e-12)
    ):
        raise ValueError("Applied body mass or inertia differs from the planned load")
    return {
        **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in factors.items()},
        "payload_kg": kg,
        "total_mass_kg": float(model.body_subtreemass[bodies[0]]),
        "delay_steps": int(delay),
        "physics_dt_s": float(model.opt.timestep),
        "delay_ms": delay_ms,
        "observation_noise": env.observation_noise_active,
    }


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
    def __init__(self, identity: PlantIdentity, name: str, change: dict[str, float], thresholds: FollowThresholds):
        self.identity = identity
        self.name = name
        self.change = change
        self.thresholds = thresholds
        self.rows: list[dict[str, Any]] = []
        self.draws: list[dict[str, Any]] = []

    def configure(self, env: Any, recorder: Any) -> None:
        # One disposable environment per condition, restoring the original model at each reset.
        if "payload_kg" in self.change:
            add_replay_payload(env, self.change["payload_kg"])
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
        settings = _draw(env, self.change)
        key = {"condition": self.name, "seed": ep.seed, "schedule_sha256": canonical_json_sha256(planned)}
        self.draws.append({**key, **settings, "commands": planned})
        report = robot_load_report(
            trace, env, self.identity.model_id, 0, physics_revision=self.identity.physics_revision
        )
        drives = report["drives"]
        loads = {
            row["actuator"]: row["rolling_1s_utilization"]
            for row in drives
            if row["rolling_1s_utilization"] is not None
        }
        if ep.length * ep.dt >= 1 and len(loads) != self.identity.nu:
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
                "peak_1s_load_ratio": max(loads.values(), default=None),
                "peak_1s_drive": max(loads, key=loads.__getitem__, default=None),
                "over_rating_drives": sorted(name for name, ratio in loads.items() if ratio > 1.0),
                "any_drive_near_limit_ms": drives[0]["any_near_limit_ms"],
                **{k: settings[k] for k in ("friction", "delay_ms", "payload_kg", "total_mass_kg")},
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
    kwargs = dict(config["env_kwargs"])
    if "friction" in change:
        kwargs["randomize_friction"] = (change["friction"], change["friction"])
    if "delay_ms" in change:
        kwargs["actuation_delay_eval_s"] = change["delay_ms"] / 1000
    if predict is None:
        action, _ = guide_action(identity, config)

        def predict(_obs: np.ndarray) -> np.ndarray:
            return action

    diagnostic = _Condition(identity, name, change, thresholds)
    roll_command_panel(
        identity.model_id,
        {**config, "env_kwargs": kwargs},
        predict=predict,
        plan=plan,
        thresholds=thresholds,
        plant_identity=identity,
        diagnostics=diagnostic,
    )
    return diagnostic.rows, diagnostic.draws
