"""Model coverage, configuration, controls and completion semantics for the paired evaluation CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from environments.shared.file_io import sha256_file
from environments.shared.model_id import ModelId
from environments.shared.motion.robustness_marine import run_marine
from environments.shared.reporting import robustness, robustness_batch
from environments.shared.reporting.robustness_suite import (
    DEFAULT_PROFILES,
    available_models,
    condition_fields,
    load_suite,
    plan_panel,
    suite_for,
)
from environments.shared.scripts.robustness_report import DEFAULT_SUITE, main
from environments.shared.species_names import curriculum_model_ids, model_entry
from environments.shared.swimmer_config import FIN, SPECIES

ANIMAL = ModelId("velociraptor_mongoliensis", "anatomical")
ROBOT = ModelId("triceratops_horridus", "robot")
SWIMMER = ModelId(FIN, "anatomical")


def _profiles(path: Path, *edits: tuple[str, str]) -> Path:
    text = DEFAULT_PROFILES.read_text()
    for old, new in edits:
        assert old in text
        text = text.replace(old, new, 1)
    path.write_text(text)
    return path


def test_profiles_cover_each_species_and_embodiment_once(capsys):
    expected = {*curriculum_model_ids(), *(ModelId(species, "anatomical") for species in SPECIES)}
    assert set(available_models()) == expected and len(available_models()) == len(expected)
    assert main(["--list"], marine_runner=run_marine) == 0
    listing = capsys.readouterr().out.splitlines()
    assert len(listing) == len(expected)
    for model in expected:
        suite = suite_for(model)
        assert model.matches(suite.raw) and suite.raw["conditions"] == suite.conditions
        assert suite.raw["enabled"] and suite.conditions["baseline"] == {}
        assert set(suite.conditions) - {"baseline"} <= condition_fields(model).keys()
        assert ("guide" in suite.raw["controllers"]) == (model == ROBOT)
        assert not set(suite.panels["development"]).intersection(suite.panels["confirmation"])
        if model.species in SPECIES:
            assert suite.raw["gait"] == ("fin" if model.species == FIN else "jet")
            assert set(suite.conditions) == {"baseline", "net_weight", "hull_drag"}
        else:
            assert model_entry(model)["gait"] == suite.raw["gait"]
            assert ("slow_servo" in suite.conditions) == (model.embodiment == "robot")
        assert sum(line.startswith(f"{model.species} {model.embodiment} ") for line in listing) == 1
    assert set(load_suite(DEFAULT_SUITE).conditions) == {"baseline", "low_friction", "payload", "slow_servo"}


def test_disabled_stresses_preserve_normal_evaluation_and_change_protocol(tmp_path):
    off = _profiles(tmp_path / "off.toml", ("enabled = true", "enabled = false"))
    suite = suite_for(ROBOT, off)
    assert suite == suite_for(ROBOT, baseline_only=True)
    assert not suite.raw["enabled"] and suite.conditions == {"baseline": {}}
    assert not suite.raw["units"]
    for model in available_models():
        assert suite_for(model, off).conditions == {"baseline": {}}
    with pytest.raises(ValueError, match="baseline-only"):
        suite_for(ROBOT, off, conditions=["payload"])
    kwargs = dict(controller="guide", panel="development", dry_run=True)
    control = robustness.run_suite(suite, **kwargs)
    stress = robustness.run_suite(suite_for(ROBOT, conditions=["payload"]), **kwargs)
    assert control["evaluation"] == stress["evaluation"] and control["seeds"] == stress["seeds"]
    assert control["task_sha256"] == stress["task_sha256"]
    assert control["protocol_sha256"] != stress["protocol_sha256"]
    assert control["episodes"] == 20 and stress["episodes"] == 40


def test_model_override_isolated_and_single_factor(tmp_path):
    path = tmp_path / "custom.toml"
    path.write_text(
        DEFAULT_PROFILES.read_text()
        + """
[overrides.velociraptor_mongoliensis.anatomical]
low_friction = { friction = 0.55 }
"""
    )
    assert suite_for(ANIMAL, path).conditions == {"baseline": {}, "low_friction": {"friction": 0.55}}
    other = ModelId("triceratops_horridus", "anatomical")
    assert suite_for(other, path) == suite_for(other)
    assert suite_for(ROBOT, path) == suite_for(ROBOT)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("enabled = true", 'enabled = "true"', "boolean"),
        ("start = 91000", "start = 92001", "overlap"),
        ("start = 92000", "start = 93018", "reserved seed"),
        ("mass_scale = 1.10", "mass_scale = 0", "positive"),
        ("mass_scale = 1.10", "mass_scale = nan", "finite"),
        ("mass_scale = 1.10", "mass_scale = 1.1, friction = 0.3", "exactly"),
        ("heavier = { mass_scale = 1.10 }", "slow_servo = { delay_ms = 10 }", "unsupported"),
        ("overrides.triceratops_horridus.robot", "overrides.velociraptor_mongoliensis.robot", "Unknown"),
    ],
)
def test_invalid_profiles_fail_before_rollout(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        suite_for(ANIMAL, _profiles(tmp_path / "custom.toml", (old, new)))


def test_cli_selects_swimming_control_and_keeps_the_original_guide(tmp_path, capsys):
    out = tmp_path / "results"
    common = ["--dry-run", "--out-dir", str(out)]
    assert main([*common, "--controller", "guide"]) == 0
    assert "80 episodes" in capsys.readouterr().out
    for options, expected in [(["--no-stress"], 40), (["--condition", "hull_drag"], 80)]:
        args = [*common, "--controller", "zero", "--model-id", SWIMMER.species, SWIMMER.embodiment, *options]
        assert main(args, marine_runner=run_marine) == 0
        assert f"{expected} episodes" in capsys.readouterr().out
    assert not out.exists()


@pytest.mark.parametrize(
    "selector",
    [
        ["--all"],
        ["--all-land", "--stage-dir", "untrusted"],
        ["--model-id", "velociraptor_mongoliensis", "robot"],
        ["--model-id", FIN, "anatomical"],
        ["--model-id", ANIMAL.species, ANIMAL.embodiment, "--condition", "slow_servo"],
        ["--model-id", ANIMAL.species, ANIMAL.embodiment, "--condition", "heavier", "--baseline-only"],
        ["--model-id", ANIMAL.species, ANIMAL.embodiment] * 2,
    ],
)
def test_cli_refuses_invalid_or_unavailable_model_requests(selector, tmp_path):
    out = tmp_path / "invalid"
    with pytest.raises(SystemExit) as error:
        main(["--controller", "zero", *selector, "--out-dir", str(out)])
    assert error.value.code == 2 and not out.exists()


def test_batch_validates_every_model_before_replay_and_never_marks_a_partial_result(tmp_path, monkeypatch):
    root = tmp_path / "batch"
    calls = []

    def fail(suite, *, dry_run, **kwargs):
        calls.append((suite.model_id, dry_run))
        if not dry_run:
            raise ValueError("failed simulation")
        return {}

    monkeypatch.setattr(robustness_batch, "run_suite", fail)
    suites = [suite_for(ANIMAL), suite_for(ROBOT)]
    with pytest.raises(ValueError, match="failed simulation"):
        robustness_batch.run_batch(suites, panel="development", out_dir=root)
    assert calls == [(ANIMAL, True), (ROBOT, True), (ANIMAL, False)]
    assert not (root / "manifest.json").exists()
    with pytest.raises(ValueError, match="new batch"):
        robustness_batch.run_batch(suites, panel="development", out_dir=root)


def test_batch_reports_are_separate_and_baseline_only_is_a_real_replay(tmp_path, monkeypatch):
    def short(suite, panel, config):
        plan, exposure = plan_panel(suite, panel, config)
        config["env_kwargs"]["max_episode_steps"] = 3
        return replace(plan, seeds=plan.seeds[:1], families=plan.families[:1]), exposure

    monkeypatch.setattr(robustness, "plan_panel", short)
    root = tmp_path / "results"
    ids = ["--model-id", ROBOT.species, "anatomical", "--model-id", ROBOT.species, "robot"]
    assert main(["--controller", "zero", *ids, "--baseline-only", "--out-dir", str(root)]) == 0
    batch = json.loads((root / "manifest.json").read_text())
    assert batch["diagnostic_only"] and batch["episodes"] == 2 and len(batch["models"]) == 2
    for record in batch["models"]:
        folder = ModelId.from_record(record).path(root)
        assert sha256_file(folder / "manifest.json") == record["manifest_sha256"]
        summary = json.loads((folder / "summary.json").read_text())
        assert list(summary["conditions"]) == ["baseline"] and not summary["worst_conditions"]
        report = (folder / "summary.md").read_text()
        assert "Baseline only" in report and ("Peak torque" in report) == (record["embodiment"] == "robot")
        assert (folder / "summary.md").relative_to(root).as_posix() in (root / "summary.md").read_text()
