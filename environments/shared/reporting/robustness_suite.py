"""Validate a paired Follow diagnostic and plan its requests without stepping a policy."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..actuation_delay import validate_actuation_delay
from ..behavior_evaluation import summarize_episode
from ..command_frame import COMMAND_STREAM_DOMAIN
from ..command_tracking_panel import MAX_PANEL_SCAN, CommandPanelPlan, plan_command_panel
from ..constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from ..curriculum.command_tracking_gate import (
    COMMAND_PANEL_PROTOCOL,
    COMMAND_TRACKING_GATE_KIND,
    FollowThresholds,
    command_config_from,
    thresholds_from_curriculum,
)
from ..direction_commands import DirectionCommandController
from ..gait.locomotion_metrics import GAIT_MEASUREMENT
from ..model_id import ModelId
from ..paths import REPOSITORY_ROOT
from ..seed_plan import RECOVERY_REFERENCE_SEEDS
from ..species_names import curriculum_model_ids, model_entry
from ..species_registry import env_class
from ..swimmer_config import FIN
from ..swimmer_config import SPECIES as SWIMMERS

SUITE_SCHEMA = "mesozoic.robustness-suite/v1"
PROFILE_SCHEMA = "mesozoic.robustness-suite/v2"
DEFAULT_PROFILES = REPOSITORY_ROOT / "configs" / "robustness_follow_v2.toml"
_MODEL = ModelId("triceratops_horridus", "robot")
_UNITS = {"friction": "absolute sliding coefficient", "delay_ms": "ms", "payload_kg": "kg"}
_FIELDS = {"low_friction": "friction", "slow_servo": "delay_ms", "payload": "payload_kg"}


@dataclass(frozen=True)
class Suite:
    model_id: ModelId
    stage: str
    panels: dict[str, list[int]]
    conditions: dict[str, dict[str, float]]
    raw: dict[str, Any]


def _table(value: Any, name: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{name} must contain exactly {sorted(keys)}")
    return value


def _panels(value: Any) -> dict[str, list[int]]:
    blocks = _table(value, "panels", {"development", "confirmation"})
    panels = {}
    for name, block in blocks.items():
        _table(block, name, {"start", "count"})
        start, count = block["start"], block["count"]
        if type(start) is not int or type(count) is not int or start < 0 or not 1 <= count <= MAX_PANEL_SCAN:
            raise ValueError(f"{name} requires an integer seed >= 0 and a count in [1, {MAX_PANEL_SCAN}]")
        panels[name] = list(range(start, start + count))

    if set(panels["development"]).intersection(panels["confirmation"]):
        raise ValueError("development and confirmation seeds overlap")

    # Reserve the full command scan windows, including older Hold and recovery audits.
    # ROBOT_PILOT.md used 80xxx through 85xxx, and the guide preflight used 91000.
    # Check run-specific roles separately against the actual checkpoint lineage.
    reserved = (
        range(42, 62),  # pilot training seeds 42–58 with four workers
        range(1042, 1059),  # their ranking evaluations
        range(HANDOFF_SELECTION_SEED_START, HANDOFF_SELECTION_SEED_START + MAX_PANEL_SCAN),
        range(PUBLICATION_SEED_START, PUBLICATION_SEED_START + MAX_PANEL_SCAN),
        RECOVERY_REFERENCE_SEEDS,
        range(80000, 86000),
    )
    # A custom suite may move its panels, but cannot swap their historical roles.
    # The second guide calibration panel also used development seeds (93000–93019).
    excluded = {"development": range(92000, 92100), "confirmation": (*range(91000, 91020), *range(93000, 93020))}
    for name, seeds in panels.items():
        for seed in seeds:
            if seed in excluded[name] or any(seed in block for block in reserved):
                raise ValueError(f"{name} reuses reserved seed {seed}")
    return panels


def _conditions(value: Any, fields: dict[str, str] = _FIELDS) -> dict[str, dict[str, float]]:
    if not isinstance(value, dict) or value.get("baseline") != {} or len(value) < 2:
        raise ValueError("conditions need an empty baseline and at least one stress")
    conditions: dict[str, dict[str, float]] = {}
    for name, change in value.items():
        if name == "baseline":
            conditions[name] = {}
            continue
        if name not in fields:
            raise ValueError(f"unsupported robustness condition {name!r}")
        field = fields[name]
        number = _table(change, name, {field})[field]
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise ValueError(f"{field} must be a finite nonnegative number")
        if field in ("friction", "mass_scale") and number == 0:
            raise ValueError(f"{field} must be positive")
        conditions[name] = {field: float(number)}
    return conditions


def load_suite(path: Path) -> Suite:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    _table(
        raw,
        "suite",
        {"schema", "species", "embodiment", "stage", "controllers", "units", "scoring", "panels", "conditions"},
    )
    if raw["schema"] != SUITE_SCHEMA or ModelId.from_record(raw) != _MODEL or raw["stage"] != "follow_direction":
        raise ValueError(f"expected {SUITE_SCHEMA} for {_MODEL} follow_direction")
    if raw["controllers"] != ["guide", "checkpoint"] or raw["units"] != _UNITS:
        raise ValueError("unsupported controllers or units")
    scoring = _table(
        raw["scoring"],
        "scoring",
        {"gate_kind", "protocol", "gait_measurement", "min_stop_episodes", "min_turn_episodes"},
    )
    if (scoring["gate_kind"], scoring["protocol"], scoring["gait_measurement"]) != (
        COMMAND_TRACKING_GATE_KIND,
        COMMAND_PANEL_PROTOCOL,
        GAIT_MEASUREMENT,
    ):
        raise ValueError("suite scoring differs from the current command and gait protocols")
    for key in ("min_stop_episodes", "min_turn_episodes"):
        if type(scoring[key]) is not int or scoring[key] < 5:
            raise ValueError(f"{key} must be an integer >= 5")
    return Suite(_MODEL, raw["stage"], _panels(raw["panels"]), _conditions(raw["conditions"]), raw)


def plan_panel(suite: Suite, panel: str, config: dict[str, Any]) -> tuple[CommandPanelPlan, dict[str, int]]:
    """Replay only command schedules, using nominal heading changes for planned eligibility."""
    if panel not in suite.panels:
        raise ValueError(f"unknown robustness panel {panel!r}")
    seeds = suite.panels[panel]
    env, curriculum = config["env_kwargs"], config["curriculum_kwargs"]
    thresholds = thresholds_from_curriculum(curriculum)
    commands = command_config_from(env.get("command_config"))
    if (
        curriculum["gate_kind"] != COMMAND_TRACKING_GATE_KIND
        or not isinstance(thresholds, FollowThresholds)
        or commands is None
    ):
        raise ValueError("suite needs a live Follow command stage")

    # Several species get their timestep from the MJCF and frame skip from
    # the constructor. Use the actual environment clock, never another species' defaults.
    with env_class(suite.model_id)(**env) as instance:
        steps = instance.max_episode_steps
        timestep, skip = float(instance.model.opt.timestep), instance.frame_skip
        dt = instance.dt
    if "slow_servo" in suite.conditions:
        seconds = suite.conditions["slow_servo"]["delay_ms"] / 1000
        validate_actuation_delay(
            env.get("actuation_delay_range_s") or (seconds, seconds), seconds, timestep, episode_steps=steps * skip
        )

    # Change the planner's count only. The judge always reads the original stage thresholds.
    plan = plan_command_panel(replace(thresholds, min_follow_episodes=len(seeds)), commands, seed_start=seeds[0])
    if list(plan.seeds) != seeds:
        raise ValueError("command planner changed the declared seed block")
    exposure = {"stop_episodes": 0, "turn_episodes": 0}
    for seed in seeds:
        # This is episode zero after a seeded reset. Heading differences are invariant to spawn yaw.
        controller = DirectionCommandController(commands)
        controller.reset(np.random.default_rng(np.random.SeedSequence([seed, 0, COMMAND_STREAM_DOMAIN])), 0.0)
        controller.update(steps * dt, 0.0)
        planned = summarize_episode(
            [],
            dt,
            planned_events=controller.events,
            horizon_steps=steps,
            initial_heading=0.0,
            yaw_rate_max=commands.yaw_rate_max,
            window_fill_s=commands.tracking_window_s,
        )
        for kind in ("stop", "turn"):
            exposure[f"{kind}_episodes"] += int(planned[f"eligible_{kind}_event_count"] > 0)
    for key, count in exposure.items():
        minimum = max(suite.raw["scoring"][f"min_{key}"], thresholds.min_follow_command_episodes)
        if count < minimum:
            raise ValueError(f"insufficient planned {key} in {panel}: {count} < {minimum}")
    return plan, exposure


def available_models() -> tuple[ModelId, ...]:
    """The staged models plus the open-water models."""
    return (*curriculum_model_ids(), *(ModelId(species, "anatomical") for species in SWIMMERS))


def _profile(model: ModelId) -> str:
    if model not in available_models():
        raise ValueError(f"Unknown robustness model {model}")
    return "marine" if model.species in SWIMMERS else model.embodiment


def condition_fields(model: ModelId) -> dict[str, str]:
    """The interventions that can be applied and measured on this particular model."""
    if _profile(model) == "marine":
        marine = {"net_weight": "weight", "hull_drag": "hull", "arm_drag": "arms"}
        if model.species == FIN:
            marine["fin_drag"] = "fins"
        return marine
    if model == _MODEL:
        return {**_FIELDS, **{f"joint_zero_{size}": "joint_zero_deg" for size in ("small", "medium", "large")}}
    fields = {"low_friction": "friction", "heavier": "mass_scale"}
    if model.embodiment == "robot":
        fields["slow_servo"] = "delay_ms"
    return fields


def select_conditions(suite: Suite, *, baseline_only: bool = False, conditions: Sequence[str] = ()) -> Suite:
    """Keep the baseline and the requested one-factor trials, including in the protocol hash."""
    if len(set(conditions)) != len(conditions) or "baseline" in conditions:
        raise ValueError("Choose distinct stress conditions. The baseline is automatic")
    if conditions and baseline_only:
        raise ValueError("Cannot request stresses with baseline-only evaluation")
    if missing := set(conditions).difference(suite.conditions):
        raise ValueError(f"Unavailable conditions for {suite.model_id}: {sorted(missing)}")
    selected = {
        key: change
        for key, change in suite.conditions.items()
        if key == "baseline" or (not baseline_only and (not conditions or key in conditions))
    }
    raw = dict(suite.raw, conditions=selected)
    if raw["schema"] == PROFILE_SCHEMA:
        raw["enabled"] = len(selected) > 1
        raw["units"] = {f: raw["units"][f] for change in selected.values() for f in change}
    return replace(suite, conditions=selected, raw=raw)


def suite_for(
    model_id: ModelId, path: Path = DEFAULT_PROFILES, *, baseline_only: bool = False, conditions: Sequence[str] = ()
) -> Suite:
    """Resolve only the selected model's inputs into a self-contained recorded protocol."""
    profile = _profile(model_id)
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    settings.setdefault("overrides", {})
    _table(settings, "profiles file", {"schema", "enabled", "panels", "profiles", "overrides"})
    if settings["schema"] != PROFILE_SCHEMA or type(settings["enabled"]) is not bool:
        raise ValueError(f"Expected {PROFILE_SCHEMA} and a boolean enabled flag")
    profiles = _table(settings["profiles"], "profiles", {"anatomical", "robot", "marine"})
    overrides: dict[ModelId, Any] = {}
    if not isinstance(settings["overrides"], dict):
        raise ValueError("Expected a table of model overrides")
    for species, bodies in settings["overrides"].items():
        if not isinstance(bodies, dict):
            raise ValueError(f"Invalid overrides for {species}")
        for embodiment, changes in bodies.items():
            model = ModelId(species, embodiment)
            _profile(model)
            overrides[model] = changes
    changes = overrides.get(model_id, profiles[profile])
    if not isinstance(changes, dict) or "baseline" in changes:
        raise ValueError("The baseline is automatic. Supply only single-factor stresses")
    trials = _conditions({"baseline": {}, **changes}, condition_fields(model_id))
    units = {**_UNITS, "mass_scale": "mass and inertia multiplier", "joint_zero_deg": "degrees"}
    aquatic = profile == "marine"
    scoring = (
        {"protocol": "swimmer"}
        if aquatic
        else {
            "gate_kind": COMMAND_TRACKING_GATE_KIND,
            "protocol": COMMAND_PANEL_PROTOCOL,
            "gait_measurement": GAIT_MEASUREMENT,
            "min_stop_episodes": 5,
            "min_turn_episodes": 5,
        }
    )
    raw = {
        "schema": PROFILE_SCHEMA,
        **model_id.record(),
        "stage": "follow_direction",
        "profile": profile,
        "gait": ("fin" if model_id.species == FIN else "jet") if aquatic else model_entry(model_id)["gait"],
        "controllers": ["zero", "checkpoint"] + (["guide"] if model_id == _MODEL else []),
        "panels": settings["panels"],
        "scoring": scoring,
        "units": {field: units.get(field, "multiplier") for trial in trials.values() for field in trial},
    }
    suite = Suite(model_id, "follow_direction", _panels(settings["panels"]), trials, raw)
    return select_conditions(suite, baseline_only=baseline_only or not settings["enabled"], conditions=conditions)
