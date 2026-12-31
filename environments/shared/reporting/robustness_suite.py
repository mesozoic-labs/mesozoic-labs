"""Validate the Triceratops Follow diagnostic and plan its requests without stepping a policy."""

from __future__ import annotations

import math
import tomllib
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
from ..seed_plan import RECOVERY_REFERENCE_SEEDS

SUITE_SCHEMA = "mesozoic.robustness-suite/v1"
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
    excluded = {"development": range(92000, 92100), "confirmation": range(91000, 91020)}
    for name, seeds in panels.items():
        for seed in seeds:
            if seed in excluded[name] or any(seed in block for block in reserved):
                raise ValueError(f"{name} reuses reserved seed {seed}")
    return panels


def _conditions(value: Any) -> dict[str, dict[str, float]]:
    if not isinstance(value, dict) or value.get("baseline") != {} or len(value) < 2:
        raise ValueError("conditions need an empty baseline and at least one stress")
    conditions: dict[str, dict[str, float]] = {}
    for name, change in value.items():
        if name == "baseline":
            conditions[name] = {}
            continue
        if name not in _FIELDS:
            raise ValueError(f"unsupported robustness condition {name!r}")
        field = _FIELDS[name]
        number = _table(change, name, {field})[field]
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise ValueError(f"{field} must be a finite nonnegative number")
        if field == "friction" and number == 0:
            raise ValueError("friction must be positive")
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

    steps = env["max_episode_steps"]
    dt = env["timestep"] * env["frame_skip"]
    if "slow_servo" in suite.conditions:
        seconds = suite.conditions["slow_servo"]["delay_ms"] / 1000
        validate_actuation_delay(
            env["actuation_delay_range_s"], seconds, env["timestep"], episode_steps=steps * env["frame_skip"]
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
