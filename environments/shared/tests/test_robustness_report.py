"""Short real MuJoCo panels cover instrumentation, output isolation and scenario pairing."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from environments.shared.command_tracking_panel import CommandPanelError, roll_command_panel
from environments.shared.config import load_stage_config
from environments.shared.curriculum.command_tracking_gate import classify_follow_episode, thresholds_from_curriculum
from environments.shared.file_io import sha256_file
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting import robustness as report
from environments.shared.reporting.robustness_rollout import guide_action, roll_condition
from environments.shared.reporting.robustness_suite import load_suite, plan_panel
from environments.shared.scripts.robustness_report import DEFAULT_SUITE, main
from environments.shared.species_registry import env_class


@pytest.fixture()
def sample():
    suite = load_suite(DEFAULT_SUITE)
    identity = current_plant_identity(suite.model_id)
    config = load_stage_config(suite.model_id, suite.stage)
    plan, _ = plan_panel(suite, "development", config)
    # Only shorten the simulation in these tests. Production runs retain the original task.
    config["env_kwargs"]["max_episode_steps"] = 8
    return suite, identity, config, replace(plan, seeds=plan.seeds[:2], families=plan.families[:2])


def test_instrumentation_and_noop_preserve_reference_and_reordering(sample):
    _, identity, config, plan = sample
    action, _ = guide_action(identity, config)
    original = roll_command_panel(
        identity.model_id, config, plan=plan, plant_identity=identity, predict=lambda obs: action
    )
    rows, draws = roll_condition(identity, config, plan, "baseline", {})
    thresholds = thresholds_from_curriculum(config["curriculum_kwargs"])
    for ep, row in zip(original.episodes, rows, strict=True):
        assert row["success"] == (not classify_follow_episode(ep, thresholds, require_stop=True, require_turn=True))
        assert row["tracking_fraction"] == ep.tracking_fraction
        assert row["steps"] == ep.length
        assert row["peak_1s_load_ratio"] is None
    reverse = replace(plan, seeds=plan.seeds[::-1], families=plan.families[::-1])
    other_rows, other_draws = roll_condition(identity, config, reverse, "slow_servo", {"delay_ms": 10.0})
    assert [dict(row, condition="baseline") for row in other_rows[::-1]] == rows
    assert [dict(row, condition="baseline") for row in other_draws[::-1]] == draws


def test_isolated_stresses_and_report_files(sample, tmp_path: Path):
    suite, identity, config, plan = sample
    trials = [roll_condition(identity, config, plan, name, change) for name, change in suite.conditions.items()]
    rows = [dict(row, controller="guide") for batch, _ in trials for row in batch]
    draws = [draw for _, batch in trials for draw in batch]
    seeds = list(plan.seeds)
    report._check_pairs(suite, seeds, draws)
    for seed in seeds:
        actual = {draw["condition"]: draw for draw in draws if draw["seed"] == seed}
        assert actual["low_friction"]["friction"] == 0.4
        assert actual["slow_servo"]["delay_steps"] == 30
        assert actual["baseline"]["delay_steps"] == 10
        assert actual["payload"]["total_mass_kg"] == pytest.approx(actual["baseline"]["total_mass_kg"] + 1)
        assert len({draw["schedule_sha256"] for draw in actual.values()}) == 1
        assert all(draw["observation_noise"] for draw in actual.values())
    assert config["env_kwargs"]["actuation_delay_eval_s"] == 0.01
    assert list(config["env_kwargs"]["randomize_friction"]) == [0.6, 1.0]
    out = tmp_path / "report"
    manifest = report.run_suite(DEFAULT_SUITE, controller="guide", panel="development", dry_run=True)
    manifest.update(seeds=seeds, episodes=len(rows), runtime_s=1.0)
    summary = report.summarize(rows, seeds, list(suite.conditions))
    report._write_report(out, manifest, rows, draws, summary)
    assert not (out / "gate_verdict.json").exists()
    recorded = json.loads((out / "manifest.json").read_text())
    assert recorded["diagnostic_only"] and recorded["episodes"] == 8
    for name, digest in recorded["files"].items():
        assert sha256_file(out / name) == digest
    with (out / "episodes.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 8
    assert [json.loads(line) for line in (out / "draws.jsonl").read_text().splitlines()] == draws
    assert json.loads((out / "summary.json").read_text()) == summary
    assert "Simulation diagnostic only" in (out / "summary.md").read_text()
    with pytest.raises(ValueError, match="Incomplete"):
        report._check_pairs(suite, seeds, draws[:-1])
    draws[-1]["actuator_kp_scale"][0] += 0.01
    with pytest.raises(ValueError, match="Unpaired actuator"):
        report._check_pairs(suite, seeds, draws)


def test_failure_restores_nominal_physics_and_closes_the_environment(sample, monkeypatch):
    suite, identity, config, plan = sample
    cls = env_class(suite.model_id)
    close = cls.close
    closed = []
    with cls(**config["env_kwargs"]) as nominal:
        mass = nominal.model.body_mass.copy()
        friction = nominal.model.geom_friction.copy()

    def observe_close(env):
        closed.append((env.model.body_mass.copy(), env.model.geom_friction.copy()))
        close(env)

    monkeypatch.setattr(cls, "close", observe_close)
    with pytest.raises(CommandPanelError, match="nonfinite diagnostic action"):
        roll_condition(identity, config, plan, "payload", {"payload_kg": 1.0}, lambda obs: np.full(identity.nu, np.nan))
    assert closed
    np.testing.assert_array_equal(closed[-1][0], mass)
    np.testing.assert_array_equal(closed[-1][1], friction)


def test_dry_run_and_output_boundaries(tmp_path: Path, capsys):
    out = tmp_path / "probe"
    args = ["--controller", "guide", "--out-dir", str(out)]
    assert main([*args, "--dry-run"]) == 0
    assert "80 episodes" in capsys.readouterr().out
    assert not out.exists()
    (tmp_path / "provenance.json").write_text("{}")
    with pytest.raises(SystemExit):
        main(args)
    assert "inside the run" in capsys.readouterr().err
    assert not out.exists()
    with pytest.raises(ValueError, match="new output"):
        report.run_suite(DEFAULT_SUITE, controller="guide", panel="development", out_dir=tmp_path.parent)
    with pytest.raises(ValueError, match="--stage-dir"):
        report.run_suite(DEFAULT_SUITE, controller="checkpoint", panel="development", dry_run=True)
