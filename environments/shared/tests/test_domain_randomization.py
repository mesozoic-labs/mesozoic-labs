"""Configuration history is independent of both current recipes and diagnostic profiles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from environments.shared.config import load_stage_config, read_recorded_stage_config, save_stage_config
from environments.shared.model_id import ModelId
from environments.shared.randomization_record import training_randomization
from environments.shared.reporting.domain_randomization import (
    randomization_columns,
    recorded_randomization,
    setting_text,
    stage_randomization,
)
from environments.shared.species_names import curriculum_model_ids
from environments.shared.species_registry import env_class
from environments.shared.task_fingerprint import stage_task_fingerprint

TRIKE = ModelId("triceratops_horridus", "robot")


@pytest.mark.parametrize("model", curriculum_model_ids(), ids=str)
def test_recorded_settings_and_fingerprints_round_trip_for_every_land_model(tmp_path, model):
    config = load_stage_config(model, "follow_direction")
    task = stage_task_fingerprint(model, "follow_direction", stage_config=config)
    save_stage_config(
        tmp_path, "follow_direction", config, "PPO", model_id=model, env_class=env_class(model), task_fingerprint=task
    )
    record = read_recorded_stage_config(tmp_path)
    assert record is not None
    block = record["domain_randomization"]
    assert block["status"] == ("enabled" if model == TRIKE else "disabled")
    assert block["configured"] == training_randomization(config["env_kwargs"])["configured"]
    report = stage_randomization(tmp_path)
    assert report["status"] == block["status"] and not report["warnings"]
    assert report["observed"] == {} and report["episodes"] == 0
    assert record["task_fingerprint"] == task
    # Older stages can retain just the fingerprint or the complete environment block.
    old = stage_randomization(tmp_path, record={})
    assert old["source"] == "task_fingerprint.env" and old["configured"] == block["configured"]
    if model == TRIKE:
        old = recorded_randomization({"reward_weights": record["reward_weights"]})
        assert old["status"] == "enabled" and old["configured"] == block["configured"]
        assert old["configured"]["randomize_payload_kg"] == [0.0, 1.0]
        assert old["configured"]["actuation_delay_eval_s"] == 0.01
        assert old["configured"]["observation_noise_std"]["joint_position"] == 0.005


@pytest.mark.parametrize(
    "env",
    [
        {"randomize_friction": [False, 0.9]},
        {"randomize_total_mass_scale": 1},
        {"randomize_body_mass_scale": [0.9, float("inf")]},
        {"randomize_payload_kg": [-1, 1]},
        {"actuation_delay_range_s": [0.02, 0]},
        {"actuation_delay_eval_s": 0.1},
        {"observation_noise_eval": True},
        {"observation_noise_std": {"joint_position": float("nan")}},
        {"observation_noise_std": "missing"},
    ],
)
def test_damaged_ranges_are_not_disabled_or_published_as_nan(env):
    report = recorded_randomization({"reward_weights": env})
    assert report["status"] == "unknown" and report["warnings"]
    json.dumps(report, allow_nan=False)


def test_legacy_unknown_disabled_and_conflicting_evidence(tmp_path):
    assert recorded_randomization(None)["status"] == "unknown"
    assert recorded_randomization({"reward_weights": {"reset_noise_scale": 0.05}})["status"] == "unknown"
    off = {"domain_randomization": training_randomization({})}
    assert recorded_randomization(off)["status"] == "disabled"
    assert recorded_randomization({**off, "reward_weights": {"randomize_friction": [1, 1]}})["status"] == "unknown"
    assert recorded_randomization({"domain_randomization": {"status": "disabled"}})["status"] == "unknown"
    conflict = stage_randomization(tmp_path, record=off, rows=[{"domain_randomization": '{"friction":1}'}])
    assert conflict["status"] == "unknown" and conflict["warnings"]
    task = stage_task_fingerprint(TRIKE, 1)
    assert recorded_randomization({"stage": 2, "task_fingerprint": task})["status"] == "unknown"
    task["env"]["randomize_friction"] = [0.33, 0.44]
    assert recorded_randomization({"task_fingerprint": task})["status"] == "unknown"


def test_distributions_pool_the_actual_body_values_and_reject_invalid_cells(tmp_path):
    settings = {"randomize_body_mass_scale": [1, 2], "actuation_delay_range_s": [0, 0]}
    rows = [
        {},
        {"domain_randomization": "{bad"},
        {"domain_randomization": '{"body_mass_scale":[2,NaN]}'},
        {"domain_randomization": '{"friction":false}'},
        {"domain_randomization": '{"unknown_field":1}'},
        {"domain_randomization": '{"payload_kg":-1}'},
        {"domain_randomization": '{"actuation_delay_s":0,"body_mass_scale":[1,1.5]}'},
        {"domain_randomization": '{"actuation_delay_s":0,"body_mass_scale":[2,1.5]}'},
    ]
    report = stage_randomization(tmp_path, record={"env_kwargs": settings}, rows=rows)
    assert report["sampled_episodes"] == 2 and report["episodes"] == 8
    assert "5 malformed" in report["warnings"][0]
    series = report["observed"]["body_mass_scale"]
    assert series["count"] == 4 and series["episodes"] == 2
    assert series["mean"] == 1.5 and series["std"] == pytest.approx(0.125**0.5)
    assert series["histogram"] == {"low": 1, "high": 2, "counts": [1, 0, 0, 0, 0, 2, 0, 0, 0, 1]}
    delay = report["observed"]["actuation_delay_s"]
    assert delay["mean"] == delay["std"] == 0 and "histogram" not in delay
    assert setting_text("actuation_delay_range_s", [0, 0]) == "0 s (fixed)"
    columns = randomization_columns(report)
    assert columns["domain_randomization_status"] == "enabled"
    assert columns["domain_randomization_changes"] == ""
    assert json.loads(str(columns["domain_randomization_observed"])) == report["observed"]


def test_report_distinguishes_missing_samples_and_unexpected_draws(tmp_path):
    report = stage_randomization(
        tmp_path,
        record={"reward_weights": {"randomize_friction": [0.6, 1], "randomize_payload_kg": [0, 1]}},
        rows=[{"domain_randomization": '{"friction":1.2}'}],
    )
    assert len(report["warnings"]) == 2
    assert report["observed"]["friction"]["max"] == 1.2
    assert sum(report["observed"]["friction"]["histogram"]["counts"]) == 0
    (tmp_path / "train_episodes.csv").write_bytes(b"\xff")
    report = stage_randomization(tmp_path)
    assert report["episodes"] == 0 and report["warnings"]


def test_parent_changes_follow_the_recorded_edge_and_never_compare_another_model(tmp_path: Path):
    from environments.shared.result_bundle import ANCESTORS_DIRNAME

    parent = tmp_path / ANCESTORS_DIRNAME / "hold"
    parent.mkdir(parents=True)
    task = stage_task_fingerprint(TRIKE, 1)
    prior = {**TRIKE.record(), "stage": 1, "task_fingerprint": task}
    config = parent / "stage_config.json"
    config.write_text(json.dumps(prior))
    child = tmp_path / "02_recover"
    child.mkdir()
    record = {
        **TRIKE.record(),
        "stage": "recover",
        "domain_randomization": training_randomization({}),
        "run": {"parent_run_id": "reuse", "parent_task_sha256": task["task_sha256"]},
    }
    report = stage_randomization(child, record=record)
    assert report["previous_stage"] == "hold"
    assert report["changes"]["randomize_friction"] == {"before": [0.6, 1], "after": None}
    current = dict(record, domain_randomization=training_randomization(task["env"]))
    assert stage_randomization(child, record=current)["changes"] == {}
    config.write_text(json.dumps({**prior, "embodiment": "anatomical"}))
    assert stage_randomization(child, record=record)["changes"] is None
    config.write_text(json.dumps(prior))
    mismatch = {**record, "run": {"parent_run_id": "reuse", "parent_task_sha256": "missing"}}
    assert stage_randomization(child, record=mismatch)["changes"] is None


def test_partial_archive_can_retain_only_progress(tmp_path: Path):
    settings = training_randomization({"observation_noise_std": {"joint_velocity": 0.05}})
    (tmp_path / "progress.json").write_text(json.dumps({"domain_randomization": settings}))
    report = stage_randomization(tmp_path)
    assert report["source"] == "progress.json" and report["status"] == "enabled"
    assert report["configured"]["observation_noise_std"] == {"joint_velocity": 0.05}
    assert report["observed"] == {}
