"""The Triceratops diagnostic plans eligibility from the requests alone."""

from dataclasses import replace
from pathlib import Path

import pytest

from environments.shared.behavior_evaluation import plan_command_episode, summarize_episode
from environments.shared.config import load_stage_config
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.reporting.robustness_suite import load_suite, plan_panel
from environments.shared.species_registry import env_class

SUITE = REPOSITORY_ROOT / "configs" / "triceratops_horridus" / "robot" / "robustness_follow_v1.toml"


def _edited(tmp_path: Path, old: str, new: str) -> Path:
    path = tmp_path / "suite.toml"
    source = SUITE.read_text(encoding="utf-8")
    assert old in source
    path.write_text(source.replace(old, new), encoding="utf-8")
    return path


def test_development_plan_agrees_with_actual_follow_resets() -> None:
    suite = load_suite(SUITE)
    assert suite.panels["confirmation"] == list(range(92000, 92100))
    assert suite.conditions == {
        "baseline": {},
        "low_friction": {"friction": 0.4},
        "slow_servo": {"delay_ms": 30.0},
        "payload": {"payload_kg": 1.0},
    }
    config = load_stage_config(suite.model_id, suite.stage)
    plan, exposure = plan_panel(suite, "development", config)
    assert plan.seeds == tuple(range(91000, 91020))
    assert exposure == {"stop_episodes": 12, "turn_episodes": 18}

    # Use the real reset heading and controller, without taking actions or seeing outcomes.
    with env_class(suite.model_id)(**config["env_kwargs"]) as env:
        measured = {"stop_episodes": 0, "turn_episodes": 0}
        commands = config["env_kwargs"]["command_config"]
        for seed in plan.seeds:
            env.reset(seed=seed)
            heading, requests = plan_command_episode(env, env.max_episode_steps * env.dt)
            report = summarize_episode(
                [],
                env.dt,
                horizon_steps=env.max_episode_steps,
                initial_heading=heading,
                planned_events=requests,
                yaw_rate_max=commands.yaw_rate_max,
                window_fill_s=commands.tracking_window_s,
            )
            for kind in ("stop", "turn"):
                measured[f"{kind}_episodes"] += int(report[f"eligible_{kind}_event_count"] > 0)
    assert exposure == measured


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("suite/v1", "suite/v2", "expected"),
        ("follow_direction", "locomote", "expected"),
        ("command_panel/v3", "command_panel/v2", "scoring"),
        ('"ms"', '"s"', "units"),
        ("min_stop_episodes = 5", "min_stop_episodes = 4", "min_stop_episodes"),
        ("count = 20", "count = true", "count"),
        ("count = 20", "count = -1", "count"),
        ("start = 92000", "start = 91019", "overlap"),
        ("start = 91000", "start = 3041", "reserved seed"),
        ("start = 91000", "start = 12042", "reserved seed"),
        ("start = 91000", "start = 79999", "reserved seed 80000"),
        ("baseline = {}", "baseline = { friction = 1.0 }", "baseline"),
        ("low_friction =", "bad =", "unsupported"),
        ("friction = 0.40", "friction = 0.4, delay_ms = 10.0", "low_friction"),
        ("friction = 0.40", "friction = 0", "positive"),
        ("delay_ms = 30.0", "delay_ms = inf", "delay_ms"),
        ("payload_kg = 1.0", "payload_kg = true", "payload_kg"),
        ("payload_kg = 1.0", "payload_kg = -1.0", "payload_kg"),
    ],
)
def test_invalid_protocols_are_refused(tmp_path: Path, old: str, new: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        load_suite(_edited(tmp_path, old, new))


@pytest.mark.parametrize("delay", ["30.5", "25000"])
def test_delay_requires_whole_physics_steps_shorter_than_horizon(tmp_path: Path, delay: str) -> None:
    suite = load_suite(_edited(tmp_path, "delay_ms = 30.0", f"delay_ms = {delay}"))
    with pytest.raises(ValueError, match="actuation_delay_eval_s"):
        plan_panel(suite, "development", load_stage_config(suite.model_id, suite.stage))


@pytest.mark.parametrize(("field", "kind"), [("stop_probability", "stop"), ("turn_increment_max", "turn")])
def test_schedule_without_coverage_is_refused(field: str, kind: str) -> None:
    suite = load_suite(SUITE)
    config = load_stage_config(suite.model_id, suite.stage)
    env = config["env_kwargs"]
    env["command_config"] = replace(env["command_config"], **{field: 0.0})
    with pytest.raises(ValueError, match=f"insufficient planned {kind}_episodes"):
        plan_panel(suite, "development", config)


def test_switching_roles_cannot_release_a_held_out_block(tmp_path: Path) -> None:
    path = _edited(tmp_path, "start = 92000", "start = 93000")
    path.write_text(path.read_text().replace("91000", "92099"))
    with pytest.raises(ValueError, match="reserved seed 92099"):
        load_suite(path)
    path = _edited(tmp_path, "start = 91000", "start = 93000")
    path.write_text(path.read_text().replace("92000", "91000"))
    with pytest.raises(ValueError, match="reserved seed 91000"):
        load_suite(path)
