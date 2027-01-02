"""The swimmers keep their native command and two-timestep passing criteria."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from environments.shared.file_io import sha256_file
from environments.shared.model_id import ModelId
from environments.shared.motion import robustness_marine as marine
from environments.shared.motion.swimming import SwimmingEnv
from environments.shared.reporting.robustness_suite import suite_for
from environments.shared.swimmer_config import FIN, SPECIES


def _small(species=FIN, **kwargs):
    suite = suite_for(ModelId(species, "anatomical"), **kwargs)
    panels = dict(suite.panels, development=suite.panels["development"][:1])
    raw = dict(suite.raw, panels=dict(suite.raw["panels"], development={"start": panels["development"][0], "count": 1}))
    return replace(suite, panels=panels, raw=raw)


@pytest.fixture
def short_trials(monkeypatch):
    # Use real resets, hydrodynamics and screen logic. A shortened swimmer trial can never pass.
    init = SwimmingEnv.__init__

    def short(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.max_steps = 2

    monkeypatch.setattr(SwimmingEnv, "__init__", short)


@pytest.mark.parametrize("species", SPECIES)
def test_swimmer_reports_pair_the_same_3d_command_and_physics_starts(species, short_trials, tmp_path):
    suite = _small(species)
    out = tmp_path / "results"
    args = dict(controller="zero", panel="development", out_dir=out)
    preview = marine.run_marine(suite, dry_run=True, **args)
    assert preview["episodes"] == 6 and not out.exists()
    result = marine.run_marine(suite, **args)
    assert result["diagnostic_only"] and result["protocol_sha256"] == preview["protocol_sha256"]
    for name, digest in result["files"].items():
        assert sha256_file(out / name) == digest
    with (out / "episodes.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6 and {row["failures"] for row in rows} == {"incomplete"}
    assert not any(row["mean_velocity_error_m_s"] for row in rows)  # ended before scoring
    draws = [json.loads(line) for line in (out / "draws.jsonl").read_text().splitlines()]
    assert len({d["reset_sha256"] for d in draws}) == len({d["schedule_sha256"] for d in draws}) == 1
    assert draws[0]["commands"]["target_vertical_speed_m_s"] != 0
    assert {draw["timestep_ms"] for draw in draws} == {1, 2}
    for ms in (1, 2):
        by_name = {row["condition"]: row for row in draws if row["timestep_ms"] == ms}
        reference = by_name["baseline"]["net_weight_N"]
        assert by_name["net_weight"]["net_weight_N"] == pytest.approx(2 * reference)
        assert by_name["hull_drag"]["net_weight_N"] == reference
        assert len({settings["plant_sha256"] for settings in by_name.values()}) == 3
    summary = json.loads((out / "summary.json").read_text())
    assert summary["episodes"] == 6 and summary["paired_resets"] == 1
    assert summary["conditions"]["net_weight"]["failure_counts"] == {"incomplete": 1}
    assert summary["conditions"]["hull_drag"]["lost"] == 0
    assert "1 ms" in (out / "summary.md").read_text()
    with pytest.raises(ValueError, match="new swimmer output"):
        marine.run_marine(suite, **args)


def test_pair_pass_requires_both_timesteps_and_a_matching_reset(short_trials):
    suite = _small(conditions=["hull_drag"])
    task = marine.Task(FIN, suite.stage)
    seeds = suite.panels["development"]
    rows, draws = marine._roll(task, "baseline", {}, seeds, None)
    other, settings = marine._roll(task, "hull_drag", {"hull": 1.2}, seeds, None)
    rows.extend(other)
    draws.extend(settings)
    for row in rows[:3]:
        row.update(success=True, failures=[])
    result = marine._summarize(rows, draws, seeds, suite.conditions)
    assert result["conditions"]["hull_drag"]["lost_seeds"] == seeds
    assert result["conditions"]["hull_drag"]["success_delta_pp"] == -100
    with pytest.raises(ValueError, match="Missing"):
        marine._summarize(rows[:-1], draws, seeds, suite.conditions)
    draws[-1]["reset_sha256"] = "changed"
    with pytest.raises(ValueError, match="Unpaired"):
        marine._summarize(rows, draws, seeds, suite.conditions)


def test_off_is_baseline_only_and_physics_fault_writes_no_report(tmp_path, short_trials, monkeypatch):
    suite = _small(baseline_only=True)
    args = dict(controller="zero", panel="development")
    out = tmp_path / "baseline"
    manifest = marine.run_marine(suite, out_dir=out, **args)
    assert manifest["episodes"] == 2 and not manifest["suite"]["enabled"]
    assert json.loads((out / "summary.json").read_text())["worst_conditions"] == []
    original_step = SwimmingEnv.step

    def fault(self, action):
        self.data.warning.number[0] = 1
        return original_step(self, action)

    monkeypatch.setattr(SwimmingEnv, "step", fault)
    with pytest.raises(ValueError, match="Invalid swimmer physics"):
        marine.run_marine(suite, out_dir=tmp_path / "fault", **args)
    assert not (tmp_path / "fault").exists()


def test_reject_unsupported_swimmer_profiles_and_protect_training_tree(tmp_path):
    suite = _small(SPECIES[1])
    args = dict(controller="zero", panel="development", dry_run=True)
    for trial in ({"fin_drag": {"fins": 0.8}}, {"hull_drag": {"hull": 100}}, {"payload": {"payload_kg": 1}}):
        with pytest.raises(ValueError, match="Unsupported|Unknown"):
            marine.run_marine(replace(suite, conditions={"baseline": {}, **trial}), **args)
    (tmp_path / "settings.json").write_text("{}")
    with pytest.raises(ValueError, match="outside the swimmer run"):
        marine.run_marine(suite, out_dir=tmp_path / "probe", **args)


def test_invalid_actions_are_rejected_before_stepping():
    task = marine.Task(FIN, "follow_direction")

    class Invalid:
        def predict(self, obs, deterministic):
            assert deterministic
            return np.full(4, np.nan), None

    with task.factory() as env, pytest.raises(ValueError, match="Invalid swimmer action"):
        marine._episode(env, task, 91000, Invalid())
    assert env.steps == 0


def test_trusted_ppo_replay_preserves_archive_and_refuses_overlapping_training_seed(tmp_path, short_trials):
    sb3 = pytest.importorskip("stable_baselines3")
    suite = _small(baseline_only=True)
    task = marine.Task(FIN, suite.stage)
    with task.factory() as env:
        model = sb3.PPO("MlpPolicy", env, seed=42, n_steps=2, batch_size=2, device="cpu")
    model.marine_species = FIN
    model.marine_behavior = suite.stage
    model.marine_plant = marine.current_plant(FIN)
    model.marine_decision_s = marine.DECISION_S
    model.marine_command_schema = task.command_metadata["command_schema"]
    checkpoint = tmp_path / "swimmer.zip"
    model.save(checkpoint)
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    args = dict(controller="checkpoint", panel="development", checkpoint=checkpoint)
    manifest = marine.run_marine(suite, out_dir=tmp_path / "result", **args)
    assert manifest["source"]["checkpoint_sha256"] == before == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="cannot be used"):
        marine.run_marine(_small(SPECIES[1]), dry_run=True, **args)
    model.seed = suite.panels["confirmation"][0]
    model.save(checkpoint)
    with pytest.raises(ValueError, match="training seed"):
        marine.run_marine(suite, dry_run=True, **args)
    screen = tmp_path / "screen.json"
    record = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seeds": suite.panels["development"],
    }
    screen.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checkpoint screen seeds"):
        marine.run_marine(suite, dry_run=True, **args)
    screen.write_text("{}")
    with pytest.raises(ValueError, match="recorded swimmer screen"):
        marine.run_marine(suite, dry_run=True, **args)
