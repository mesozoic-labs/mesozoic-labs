"""Read-only Follow diagnostics on a real, small SB3 policy and a recorded chain of parents."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from environments.shared.command_tracking_panel import plan_command_panel
from environments.shared.config import load_stage_config, save_stage_config
from environments.shared.constants import HANDOFF_SELECTION_SEED_START
from environments.shared.curriculum.command_tracking_gate import HANDOFF_SELECTION_RULES, thresholds_from_curriculum
from environments.shared.curriculum.gate_schema import gate_config_view
from environments.shared.file_io import sha256_file
from environments.shared.gait.locomotion_metrics import GAIT_MEASUREMENT
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import attach_plant_identity, current_plant_identity
from environments.shared.reporting.handoff_choice import _pair_record, _record_choice
from environments.shared.reporting.robustness import run_suite
from environments.shared.reporting.robustness_policy import load_policy
from environments.shared.reporting.robustness_suite import suite_for
from environments.shared.result_bundle import write_gate_verdict
from environments.shared.run_layout import ARTIFACT_LAYOUT, ARTIFACT_LAYOUT_KEY, StageLayout
from environments.shared.seed_plan import curriculum_seed_roles
from environments.shared.species_names import curriculum_model_ids
from environments.shared.species_registry import env_class
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname
from environments.shared.task_fingerprint import (
    MODEL_TASK_ATTRIBUTE,
    attach_task_fingerprint,
    attach_task_lineage,
    stage_task_fingerprint,
    validate_recorded_task,
)

MODEL = ModelId("triceratops_horridus", "robot")
STAGE = "follow_direction"


def _write_handoff(root: Path, model_id: ModelId):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    provenance = {
        ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT,
        "training_seed": 42,
        "parallel_envs": 4,
        "seed_roles": curriculum_seed_roles(42),
    }
    (root / "provenance.json").write_text(json.dumps(provenance))
    identity = current_plant_identity(model_id)
    cls = env_class(model_id)
    previous = parent = None
    for entry in load_stage_manifest(model_id).chain_for(STAGE):
        config = load_stage_config(model_id, entry.reference)
        task = stage_task_fingerprint(model_id, entry.reference, stage_config=config, plant_identity=identity)
        stage = root / "stages" / stage_dirname(model_id, entry.id)
        models = StageLayout(stage).checkpoints
        models.mkdir(parents=True)
        save_stage_config(
            stage,
            entry.reference,
            config,
            "ppo",
            {"seed": 42, "n_envs": 4},
            cls,
            model_id=model_id,
            plant_identity=identity,
            task_fingerprint=task,
            load_path=str(previous) if previous else None,
            load_mode="initialize_next_stage" if previous else None,
        )
        checkpoint, stats = models / "best_model.zip", models / "best_model_vecnorm.pkl"
        if entry.id == STAGE:
            break
        # Ancestors need only their saved identities and handoff hashes, never inference.
        with zipfile.ZipFile(checkpoint, "w") as archive:
            archive.writestr("data", json.dumps({MODEL_TASK_ATTRIBUTE: task}))
        stats.write_bytes(b"ancestor")
        gate = gate_config_view(config["curriculum_kwargs"])
        write_gate_verdict(
            stage,
            model_id=model_id,
            stage=entry.reference,
            stage_id=entry.id,
            gate_kind=gate["gate_kind"],
            gate_schema_version=gate["gate_schema_version"],
            passed=True,
            failures=[],
            task_sha256=task["task_sha256"],
            judged_by="test",
            checkpoint=checkpoint,
            normalization=stats,
            gate_config=gate,
        )
        previous, parent = checkpoint, task

    norm = VecNormalize(DummyVecEnv([lambda: cls(**config["env_kwargs"])]))
    try:
        policy = PPO("MlpPolicy", norm, seed=42, device="cpu", n_steps=8, batch_size=8, policy_kwargs={"net_arch": [8]})
        norm.reset()
        sample = np.linspace(-1, 1, identity.observation_dim)
        expected = policy.predict(norm.normalize_obs(sample), deterministic=True)[0]
        for artifact in (policy, norm):
            attach_plant_identity(artifact, identity)
        attach_task_fingerprint(policy, task)
        lineage = validate_recorded_task(parent, task, mode="initialize_next_stage")
        assert lineage is not None
        attach_task_lineage(policy, lineage)
        policy.save(checkpoint)
        norm.save(str(stats))
    finally:
        norm.close()
    thresholds = thresholds_from_curriculum(config["curriculum_kwargs"])
    plan = plan_command_panel(
        thresholds, config["env_kwargs"]["command_config"], seed_start=HANDOFF_SELECTION_SEED_START
    )
    winner = {"name": checkpoint.stem, **_pair_record(str(checkpoint), str(stats))}
    _record_choice(
        models,
        model_id=model_id,
        stage=STAGE,
        stage_config=config,
        kind=config["curriculum_kwargs"]["gate_kind"],
        rule=HANDOFF_SELECTION_RULES[thresholds.profile],
        seed_start=plan.seed_start,
        plan=plan.as_dict(),
        scored=[winner],
        winner=winner,
        best_key=(),
        extra={"profile": thresholds.profile, "gait_measurement": GAIT_MEASUREMENT},
    )
    write_gate_verdict(
        stage,
        model_id=model_id,
        stage=STAGE,
        stage_id=STAGE,
        gate_kind=config["curriculum_kwargs"]["gate_kind"],
        gate_schema_version=1,
        passed=True,
        failures=[],
        task_sha256=task["task_sha256"],
        judged_by="test",
        checkpoint=checkpoint,
        normalization=stats,
        gate_config=gate_config_view(config["curriculum_kwargs"]),
    )
    return stage, sample, expected


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return _write_handoff(tmp_path_factory.mktemp("follow"), MODEL)


def _load(stage, seed=91000, model_id=MODEL):
    return load_policy(
        stage, model_id, STAGE, load_stage_config(model_id, STAGE), current_plant_identity(model_id), {seed}
    )


@pytest.mark.parametrize("model_id", curriculum_model_ids(), ids=str)
def test_deterministic_frozen_policy_is_read_only(source, tmp_path, model_id):
    stage, sample, expected = source if model_id == MODEL else _write_handoff(tmp_path, model_id)

    def hashes():
        return {p: sha256_file(p) for p in stage.parents[1].rglob("*") if p.is_file()}

    before = hashes()
    dry = run_suite(suite_for(model_id), controller="checkpoint", panel="development", stage_dir=stage, dry_run=True)
    predict, metadata = _load(stage, model_id=model_id)
    assert model_id.matches(dry)
    assert dry["task_sha256"] == metadata["task_sha256"]
    assert dry["source"] == metadata
    assert metadata["training_seed"] == 42
    assert metadata["normalization_sha256"] == sha256_file(stage / "checkpoints/best_model_vecnorm.pkl")
    json.dumps(metadata, allow_nan=False)
    np.testing.assert_array_equal(predict(sample), expected)
    predict(np.zeros_like(sample))
    np.testing.assert_array_equal(predict(sample), expected)
    assert hashes() == before


@pytest.mark.parametrize(
    "other", [ModelId("triceratops_horridus", "anatomical"), ModelId("compsognathus_longipes", "robot")], ids=str
)
def test_checkpoint_cannot_cross_embodiments_or_species(source, other):
    with pytest.raises(ValueError, match="another model"):
        run_suite(suite_for(other), controller="checkpoint", panel="development", stage_dir=source[0], dry_run=True)


@pytest.mark.parametrize("seed", [42, 45, 1042, 2042, 3042, 3043])
def test_policy_panel_excludes_every_run_role(source, seed):
    with pytest.raises(ValueError, match="overlap"):
        _load(source[0], seed)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("missing", "handoff"),
        ("swapped", "handoff"),
        ("unranked", "never ranked"),
        ("parent", "descends from checkpoint"),
        ("recipe", "training configuration"),
        ("ancestor_seed", "overlap"),
        ("parent_task", "Parent task mismatch"),
        ("selection", "selection panel"),
    ],
)
def test_stale_or_mismatched_stage_has_no_fallback(source, tmp_path: Path, change, reason):
    stage = source[0]
    run = tmp_path / "run"
    shutil.copytree(stage.parents[1], run)
    stage = run / "stages" / stage.name
    models = stage / "checkpoints"
    if change == "missing":
        (models / "handoff_choice.json").unlink()
    elif change == "swapped":
        (models / "best_model_vecnorm.pkl").write_bytes(b"another pair")
    elif change == "unranked":
        for suffix in (".zip", "_vecnorm.pkl"):
            shutil.copyfile(models / f"best_model{suffix}", models / f"robust_best_model{suffix}")
    else:
        path = stage / "config/stage_config.json"
        if change == "ancestor_seed":
            path = run / "stages/01_hold/config/stage_config.json"
        if change == "selection":
            path = models / "handoff_choice.json"
        cfg = json.loads(path.read_text())
        if change in ("parent", "parent_task"):
            key = "parent_checkpoint_sha256" if change == "parent" else "parent_task_sha256"
            cfg["run"][key] = "sha256:" + "0" * 64
        elif change == "ancestor_seed":
            cfg["run"]["seed"] = 90999
        elif change == "selection":
            cfg["plan"]["seeds"][0] = 91000
        else:
            cfg["reward_weights"]["actuation_delay_eval_s"] = 0
        path.write_text(json.dumps(cfg))
    with pytest.raises((ValueError, RuntimeError), match=reason):
        _load(stage)
