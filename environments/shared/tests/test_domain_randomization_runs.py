"""Training randomization in human-readable run records and the audited Drive table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import (
    save_result_bundle,
    write_runs_summary,
    write_stage_summary,
    write_training_summary,
)
from environments.shared.reporting.run_index import build_run_index, render_run_report
from environments.shared.reporting.runs_summary import training_pivot_rows
from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY, StageLayout
from notebook_support.drive_summary import scan_logs

from .reporting_helpers import make_stage_result
from .result_bundle_helpers import _complete_bundle_inputs, _plant_identity, _write_stage_configs

MODEL = ModelId("triceratops_horridus", "robot")


def _draws(stage: Path) -> None:
    training = StageLayout(stage).training
    training.mkdir(parents=True, exist_ok=True)
    with (training / "train_episodes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timesteps", "env", "domain_randomization"])
        writer.writerow([10, 0, ""])
        writer.writerow([20, 0, json.dumps({"friction": 0.65})])
        writer.writerow([30, 0, json.dumps({"friction": 0.85})])


def test_stage_and_training_text_show_coverage_and_parent_change(tmp_path: Path) -> None:
    run = MODEL.path(tmp_path) / "ppo" / "recorded"
    run.mkdir(parents=True)
    (run / "provenance.json").write_text(json.dumps({**MODEL.record(), ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT}))
    for name, stage, low in [("01_hold", 1, 0.7), ("02_recover", "recover", 0.6)]:
        directory = run / "stages" / name / "config"
        directory.mkdir(parents=True)
        config = {**MODEL.record(), "stage": stage, "reward_weights": {"randomize_friction": [low, 1.0]}}
        (directory / "stage_config.json").write_text(json.dumps(config))
    recover = run / "stages" / "02_recover"
    _draws(recover)
    result = {**make_stage_result(1, name="recover"), "stage": "recover"}
    stage_summary = write_stage_summary(recover, result, MODEL, "PPO")
    run_summary = write_training_summary(run, [result], MODEL, "PPO", 42, 1)
    for path in (stage_summary, run_summary):
        text = " ".join(path.read_text(encoding="utf-8").split())
        assert "Domain randomization enabled" in text and "2 of 3 training episodes" in text
        assert "0.65 to 0.85, mean 0.75, SD 0.1" in text
        assert "Changes from hold" in text and "0.7" in text and "→" in text
    index = build_run_index(run)
    page = render_run_report(run, index=index)
    assert "## Domain randomization" in page and "| recover | enabled |" in page
    assert index["summary"]["nodes"][0]["domain_randomization"]["configured"] == {"randomize_friction": [0.7, 1.0]}


def test_legacy_run_with_no_settings_is_unknown(tmp_path: Path) -> None:
    run = MODEL.path(tmp_path) / "ppo" / "legacy"
    (run / "stage1").mkdir(parents=True)
    text = write_training_summary(run, [make_stage_result(1)], MODEL, "PPO", 42, 1).read_text()
    assert "Domain randomization unknown" in " ".join(text.split())
    assert "| hold | unknown |" in render_run_report(run)


def test_audited_drive_csv_and_pivot_include_logged_values(tmp_path: Path, stable_provenance) -> None:
    pytest.importorskip("pandas")
    run = MODEL.path(tmp_path) / "ppo" / "20261101_000000"
    results, configs = _complete_bundle_inputs(run, algorithm="PPO", model_id=MODEL, stage_refs=(1,))
    configs[1]["env_kwargs"]["randomize_friction"] = [0.6, 1.0]
    _write_stage_configs(run, configs, model_id=MODEL)
    _draws(run / "stage1")
    save_result_bundle(
        results,
        configs,
        MODEL,
        "PPO",
        42,
        run,
        backend="stable-baselines3",
        backend_version="test",
        parallel_envs=1,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(MODEL),
        target_deliverable=1,
    )
    scan = scan_logs(tmp_path)
    assert not scan.quarantined
    (pivot,) = training_pivot_rows(scan.rows)
    assert pivot["s1_domain_randomization_status"] == "enabled"
    with write_runs_summary(scan.rows, tmp_path / "runs_summary.csv").open(encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert row["domain_randomization_status"] == "enabled"
    assert row["domain_randomization_episodes"] == "3" and row["domain_randomization_sampled_episodes"] == "2"
    assert json.loads(row["domain_randomization_configured"])["randomize_friction"] == [0.6, 1.0]
    assert json.loads(row["domain_randomization_observed"])["friction"]["mean"] == 0.75
