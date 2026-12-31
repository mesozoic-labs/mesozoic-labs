"""A portable certification tree built by the real result bundle writer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from environments.shared import hub_bundle
from environments.shared.ancestors import record_ancestor
from environments.shared.curriculum.gate_schema import gate_config_view
from environments.shared.hub_bundle import validate_replicates, validate_run_id, verify_release
from environments.shared.plant_contract import MODEL_IDENTITY_ATTRIBUTE, PlantIdentity
from environments.shared.reporting import save_result_bundle
from environments.shared.result_bundle import initialize_result_bundle, sha256_file, write_gate_verdict
from environments.shared.run_layout import RunLayout, StageLayout
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname
from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE, stage_task_fingerprint

from .ancestors_helpers import _sb3_style_zip
from .result_bundle_helpers import (
    VELOCIRAPTOR_MONGOLIENSIS as MODEL,
)
from .result_bundle_helpers import (
    _complete_bundle_inputs,
    _plant_identity,
    _rewrite_csv_column,
    _set_evaluation_task,
    _stage_config,
)

pytestmark = pytest.mark.usefixtures("stable_provenance")


def _config(model: Any, stage: int | str) -> dict[str, Any]:
    return _stage_config(
        stage,
        "PPO",
        magnitude=1,
        curriculum={
            "gate_kind": "reward_and_length/v1",
            "gate_schema_version": 1,
            "min_avg_reward": 1.0,
            "certification_seeds": 2,
        },
    )


def make_hub_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    run_id: str = "20261121_175147",
    parent: Path | None = None,
    seed: int = 42,
    learning_rate: float = 3e-4,
) -> Path:
    """Seal a Hold or a Recover reusing Hold, with synthetic plant, judge, recipe and weights."""
    plant = PlantIdentity.from_mapping(_plant_identity())
    monkeypatch.setattr(hub_bundle, "current_plant_identity", lambda model: plant)
    monkeypatch.setattr(hub_bundle, "load_stage_config", _config)
    run = MODEL.path(tmp_path / "logs") / "ppo" / run_id
    protocol: dict[str, Any] = dict(
        hardware="local",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=plant.to_dict(),
        run_id=run_id,
    )
    initialize_result_bundle(run, model_id=MODEL, algorithm="PPO", seed=seed, **protocol)
    entry = load_stage_manifest(MODEL).by_id("recover" if parent else "hold")
    stage = entry.reference
    results, configs = _complete_bundle_inputs(
        run, algorithm="PPO", dirname=lambda ref: stage_dirname(MODEL, ref), stage_refs=(stage,)
    )
    layout = StageLayout(RunLayout(run).stages_dir / stage_dirname(MODEL, stage))
    config = configs[stage] = _config(MODEL, stage)
    task = stage_task_fingerprint(MODEL, stage, stage_config=config, plant_identity=plant)
    selected = layout.checkpoints / "best_model.zip"
    (layout.checkpoints / "best_model.pkl").rename(selected)
    _sb3_style_zip(selected, {MODEL_IDENTITY_ATTRIBUTE: plant.to_dict(), MODEL_TASK_ATTRIBUTE: task, "seed": seed})
    _set_evaluation_task(layout.stage_dir, task["task_sha256"])
    _rewrite_csv_column(
        layout.evaluation / "evaluation_selected.csv", field="checkpoint_sha256", value=sha256_file(selected)
    )
    path = layout.config / "stage_config.json"
    saved = json.loads(path.read_text())
    if parent:
        # The small reward-gate fixture stands in for the real measured Recover judge.
        monkeypatch.setattr(hub_bundle, "_recovery_profile", lambda *args: "synthetic-profile")
        _, ancestor = verify_release(parent)
        record_ancestor(run, ancestor)
        saved["run"] = {
            "load_mode": "initialize_next_stage",
            "load_path": str(ancestor.model_zip),
            "parent_run_id": parent.name,
            "parent_checkpoint_sha256": ancestor.model_sha256,
            "parent_task_sha256": ancestor.task_sha256,
        }
    saved.setdefault("run", {})["seed"] = seed
    config["ppo_kwargs"]["learning_rate"] = learning_rate
    saved["hyperparameters"] = config["ppo_kwargs"]
    saved["curriculum"] = config["curriculum_kwargs"]
    path.write_text(json.dumps({**saved, **config, "task_fingerprint": task}))
    result = results[0]
    result["model_path"] = str(selected.with_suffix(""))
    write_gate_verdict(
        layout.stage_dir,
        model_id=MODEL,
        stage=stage,
        stage_id=entry.id,
        gate_kind="reward_and_length/v1",
        gate_schema_version=1,
        passed=True,
        failures=[],
        task_sha256=task["task_sha256"],
        judged_by="reporting.stage_artifacts.generate_stage_artifacts",
        checkpoint=selected,
        normalization=Path(result["vecnorm_path"]),
        gate_config=gate_config_view(config["curriculum_kwargs"]),
        stage_result=result,
    )
    save_result_bundle(
        results, configs, MODEL, "PPO", seed, run, target_deliverable=stage, backend_version="2.7.0", **protocol
    )
    return run


def test_target_returns_the_selected_pair(tmp_path, monkeypatch):
    run = make_hub_run(tmp_path, monkeypatch)
    chain, node = verify_release(run)
    assert chain == [run]
    models = run / "stages/01_hold/checkpoints"
    assert node.stage_id == "hold"
    assert node.model_zip == models / "best_model.zip"
    assert node.normalization_path == models / "best_model_vecnorm.pkl"


def test_import_uses_only_the_sibling_even_when_the_original_still_exists(tmp_path, monkeypatch):
    parent = make_hub_run(tmp_path, monkeypatch)
    child = make_hub_run(tmp_path, monkeypatch, run_id="new-recover", parent=parent)
    dest = tmp_path / "other"
    shutil.copytree(tmp_path / "logs", dest)
    local = dest / child.parent.relative_to(tmp_path / "logs")
    chain, node = verify_release(local / child.name)
    assert chain == [local / parent.name, local / child.name]
    assert node.stage_id == "recover"
    (local / parent.name / "stages/01_hold/checkpoints/best_model_vecnorm.pkl").write_bytes(b"modified")
    with pytest.raises(ValueError, match="mismatch"):
        verify_release(local / child.name)


@pytest.mark.parametrize("name", [None, 5, {}, "auto", "", "../other", "nested/name", r"nested\name", "a" * 251])
def test_run_id_cannot_change_the_requested_sibling(name):
    with pytest.raises(ValueError, match="run ID"):
        validate_run_id(name)


@pytest.mark.parametrize("broken", ["missing", "linked", "wrong_name", "wrong_tree", "partial", "undeclared"])
def test_reject_ineligible_runs(tmp_path, monkeypatch, broken):
    run = make_hub_run(tmp_path, monkeypatch)
    layout = RunLayout(run)
    if broken == "missing":
        layout.manifest_path.unlink()
    elif broken == "linked":
        saved = layout.manifest_path.rename(tmp_path / "outside.json")
        layout.manifest_path.symlink_to(saved)
    elif broken == "wrong_name":
        run = run.rename(run.parent / "other")
    elif broken == "wrong_tree":
        tree = run.parent.rename(run.parent.with_name("ppo_quick_test"))
        run = tree / run.name
    elif broken == "partial":
        manifest = json.loads(layout.manifest_path.read_text())
        manifest["status"] = "partial"
        layout.manifest_path.write_text(json.dumps(manifest))
    else:
        (run / "extra").write_bytes(b"unsealed")
    with pytest.raises(ValueError):
        verify_release(run)


@pytest.mark.parametrize("changed", ["env_kwargs", "curriculum_kwargs"])
def test_reject_drift_from_the_current_recipe(tmp_path, monkeypatch, changed):
    run = make_hub_run(tmp_path, monkeypatch)
    config = _config(MODEL, 1)
    key = "forward_vel_weight" if changed == "env_kwargs" else "min_avg_reward"
    config[changed][key] += 1
    monkeypatch.setattr(hub_bundle, "load_stage_config", lambda model, stage: config)
    with pytest.raises(ValueError, match="Cannot reuse"):
        verify_release(run)


def test_missing_checkpoint_task_metadata(tmp_path, monkeypatch):
    run = make_hub_run(tmp_path, monkeypatch)
    monkeypatch.setattr(hub_bundle, "read_checkpoint_task_fingerprint", lambda path: None)
    with pytest.raises(ValueError, match="no task fingerprint"):
        verify_release(run)


@pytest.mark.parametrize("misdirected", [True, False])
def test_reject_changed_ancestor_even_if_its_manifest_matches(tmp_path, monkeypatch, misdirected):
    from environments.shared.result_bundle import write_artifact_manifest

    parent = make_hub_run(tmp_path, monkeypatch)
    child = make_hub_run(tmp_path, monkeypatch, run_id="new-recover", parent=parent)
    folder = child / "ancestors" / "hold"
    if misdirected:
        path = folder / "ancestor.json"
        record = json.loads(path.read_text())
        record["source_run_dir"] = "/other/tree/another-run"
        path.write_text(json.dumps(record))
        expected = "Invalid ancestor source"
    else:
        path = folder / "stage_config.json"
        record = json.loads(path.read_text())
        record["name"] = "different stage"
        path.write_text(json.dumps(record))
        expected = "Ancestor record disagrees"
    write_artifact_manifest(child, status="complete")
    with pytest.raises(ValueError, match=expected):
        verify_release(child)


def test_seed_requirement_applies_to_the_selected_runs_only(tmp_path, monkeypatch):
    nodes = [
        verify_release(make_hub_run(tmp_path, monkeypatch, run_id=f"hold-{seed}", seed=seed))[1]
        for seed in (42, 43, 44)
    ]
    assert validate_replicates(nodes) == 2
    assert validate_replicates(nodes[:1]) == 2
    with pytest.raises(ValueError, match="at least one"):
        validate_replicates([])


@pytest.mark.parametrize(
    "seed,learning_rate,problem",
    [(42, 3e-4, "Duplicate training seed"), (43, 1e-3, "same recipe")],
)
def test_reject_duplicate_or_incompatible_runs(tmp_path, monkeypatch, seed, learning_rate, problem):
    _, first = verify_release(make_hub_run(tmp_path, monkeypatch))
    second = make_hub_run(tmp_path, monkeypatch, run_id="second", seed=seed, learning_rate=learning_rate)
    with pytest.raises(ValueError, match=problem):
        validate_replicates([first, verify_release(second)[1]])


def test_replicates_check_the_measured_recovery_profile(tmp_path, monkeypatch):
    hold = make_hub_run(tmp_path, monkeypatch)
    nodes = [
        verify_release(make_hub_run(tmp_path, monkeypatch, parent=hold, run_id=f"recover-{seed}", seed=seed))[1]
        for seed in (42, 43)
    ]
    assert validate_replicates(nodes) == 2
    monkeypatch.setattr(hub_bundle, "_recovery_profile", lambda stage_dir, *args: str(stage_dir))
    with pytest.raises(ValueError, match="same recipe"):
        validate_replicates(nodes)
