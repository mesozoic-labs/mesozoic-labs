"""Read a trusted Follow handoff for offline diagnostics, without choosing or judging it again."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..command_tracking_panel import plan_command_panel
from ..config import read_recorded_stage_config
from ..curriculum.checkpoints import HANDOFF_CHOICE_FILENAME, recorded_handoff_choice
from ..curriculum.command_tracking_gate import thresholds_from_curriculum
from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
from ..curriculum.stance_heading_gate import FROZEN_VECNORMALIZE_MODE
from ..file_io import read_json_object, sha256_file
from ..model_id import ModelId
from ..plant_contract import PlantIdentity, validate_recorded_identity
from ..replication import _verify_replicate_chain
from ..result_bundle import ANCESTORS_DIRNAME, read_gate_verdict
from ..run_layout import DEFAULT_PROVENANCE_NAME, STAGE_CONFIG_FILENAME, RunLayout, StageLayout
from ..seed_plan import curriculum_seed_roles, stage_seed_conflicts
from ..species_registry import env_class
from ..stage_manifest import find_stage_dir, load_stage_manifest
from ..task_fingerprint import (
    MODEL_TASK_LINEAGE_ATTRIBUTE,
    require_checkpoint_task,
    stage_task_fingerprint,
    validate_checkpoint_lineage,
    validate_model_task,
    validate_recorded_task,
)
from .episode_trace import load_trace_policy
from .gates import _handoff_choice_refusals


def _check_seeds(run: dict, panel_seeds: set[int], source: Path) -> None:
    """Exclude every rank and its run's ranking and publication streams, including reused parents."""
    seed, count = run.get("seed"), run.get("n_envs")
    if type(seed) is not int or seed < 0 or type(count) is not int or count < 1:
        raise ValueError(f"Missing or invalid training seed or n_envs in {source}")
    roles = curriculum_seed_roles(seed)
    if run.get("evaluation_seed") not in (None, roles["checkpoint_selection_evaluation"]):
        raise ValueError(f"Inconsistent evaluation seed in {source}")
    overlap = panel_seeds.intersection(roles.values()) | {s for s in panel_seeds if seed <= s < seed + count}
    if overlap:
        raise ValueError(f"Diagnostic seeds overlap training or evaluation in {source}: {sorted(overlap)}")


def _lineage(stage_dir: Path, model_id: ModelId, stage: str, panel_seeds: set[int]) -> tuple[dict, dict]:
    """Use the same parent checkpoint checks as replication, including copied ancestor records."""
    root = RunLayout.for_stage(stage_dir).run_dir
    manifest = load_stage_manifest(model_id)
    entry = manifest.resolve(stage)
    _verify_replicate_chain(root, model_id, entry, stage_dir)
    parent_task = None
    for node in manifest.chain_for(stage):
        directory = stage_dir
        if node != entry:
            directory = root / ANCESTORS_DIRNAME / node.id
            if not directory.is_dir():
                directory = find_stage_dir(root, node.reference)
        record = read_recorded_stage_config(directory)
        if not record or not model_id.matches(record) or record.get("stage") != node.reference:
            raise ValueError(f"Missing or incompatible stage_config.json for {node.id} at {directory}")
        run = record.get("run")
        if not isinstance(run, dict):
            raise ValueError(f"Missing run metadata in {directory}")
        _check_seeds(run, panel_seeds, directory)
        if parent_task is not None and run.get("parent_task_sha256") != parent_task["task_sha256"]:
            raise ValueError(f"Parent task mismatch in {directory}")
        if node == entry and parent_task is not None:
            provenance = read_json_object(root / DEFAULT_PROVENANCE_NAME)
            if provenance is not None:
                if not isinstance(provenance.get("seed_roles"), dict) or "training_seed" not in provenance:
                    raise ValueError(f"Missing seed roles in {root}")
                conflicts = stage_seed_conflicts(run, provenance)
                if conflicts:
                    raise ValueError("; ".join(conflicts))
                if panel_seeds.intersection(provenance["seed_roles"].values()):
                    raise ValueError("Diagnostic seeds overlap recorded run seeds")
            return record, dict(parent_task)
        parent_task = require_checkpoint_task(record.get("task_fingerprint"), artifact=str(directory))
        if not model_id.matches(parent_task) or parent_task.get("stage") != node.reference:
            raise ValueError(f"Parent task names the wrong stage or model in {directory}")
        verdict = read_gate_verdict(directory)
        if not verdict or not model_id.matches(verdict) or verdict.get("task_sha256") != parent_task["task_sha256"]:
            raise ValueError(f"Parent verdict mismatch in {directory}")
    raise ValueError(f"{stage} requires a parent for Follow diagnostics")


def load_policy(
    stage_dir: Path, model_id: ModelId, stage: str, config: dict, identity: PlantIdentity, panel_seeds: set[int]
) -> tuple[Callable, dict]:
    """Load exactly the recorded pair. The caller supplies the unmodified evaluation config."""
    layout = StageLayout(stage_dir)
    models = layout.checkpoints
    choice, problem = recorded_handoff_choice(models)
    if not choice:
        raise ValueError(f"No valid recorded handoff in {models}: {problem or 'missing handoff_choice.json'}")
    if not model_id.matches(choice) or choice.get("stage") != stage:
        raise ValueError("Recorded handoff is for another model or stage")
    selected = choice["selected"]
    checkpoint, stats = models / f"{selected}.zip", models / f"{selected}_vecnorm.pkl"
    choice_path = models / HANDOFF_CHOICE_FILENAME
    if any(path.is_symlink() for path in (stage_dir, models, choice_path, checkpoint, stats)):
        raise ValueError("The diagnostic requires a local handoff without symbolic links")
    curriculum = config["curriculum_kwargs"]
    thresholds = thresholds_from_curriculum(curriculum)
    command = config["env_kwargs"]["command_config"]
    start = choice.get("selection_seed_start")
    if type(start) is not int:
        raise ValueError("Invalid handoff selection seed")
    selection = plan_command_panel(thresholds, command, seed_start=start)
    if selection.as_dict() != choice.get("plan") or panel_seeds.intersection(selection.seeds):
        raise ValueError("Invalid or overlapping handoff selection panel")
    certification = plan_command_panel(thresholds, command)
    if panel_seeds.intersection(certification.seeds):
        raise ValueError("Diagnostic seeds overlap the model's certification panel")
    task = stage_task_fingerprint(model_id, stage, stage_config=config, plant_identity=identity)
    problems = _handoff_choice_refusals(
        models,
        kind=curriculum["gate_kind"],
        stage=stage,
        gate=gate_config_sha256(gate_config_view(curriculum)),
        handoff_name=selected,
        handoff_digests=(choice["checkpoint_sha256"], choice["normalization_sha256"]),
        certification_plan=certification.as_dict(),
        task=task["task_sha256"],
    )
    if problems:
        raise ValueError("; ".join(problems))
    verdict = read_gate_verdict(stage_dir)
    if verdict and (
        not model_id.matches(verdict)
        or any(
            verdict.get(k) != choice[k]
            for k in ("stage", "gate_sha256", "task_sha256", "checkpoint_sha256", "normalization_sha256")
        )
    ):
        raise ValueError("Recorded stage verdict and selected handoff disagree")

    record, parent_task = _lineage(stage_dir, model_id, stage, panel_seeds)
    validate_recorded_identity(record.get("plant_identity"), identity, artifact=str(stage_dir))
    validate_recorded_task(record.get("task_fingerprint"), task, mode="resume_same_stage", artifact=str(stage_dir))
    weights = record.get("reward_weights")
    if (
        not isinstance(weights, dict)
        or stage_task_fingerprint(model_id, stage, env_kwargs=weights, plant_identity=identity) != task
    ):
        raise ValueError("Recorded training configuration differs from the reference task")
    validate_checkpoint_lineage(checkpoint, load_stage_manifest(model_id), stage)
    policy = load_trace_policy(
        str(checkpoint), str(stats), lambda: env_class(model_id)(**config["env_kwargs"]), plant_identity=identity
    )
    if policy.normalization.get("mode") != FROZEN_VECNORMALIZE_MODE:
        raise ValueError("Follow replay requires matched frozen VecNormalize statistics")
    validate_model_task(policy.model, task, mode="resume_same_stage", artifact=checkpoint.name)
    lineage = getattr(policy.model, MODEL_TASK_LINEAGE_ATTRIBUTE, None)
    expected = validate_recorded_task(parent_task, task, mode="initialize_next_stage")
    if not isinstance(lineage, dict) or not expected or any(lineage.get(k) != v for k, v in expected.items()):
        raise ValueError("The checkpoint's parent lineage differs from the recorded training run")

    def predict(obs: np.ndarray) -> np.ndarray:
        action: np.ndarray = np.asarray(policy.model.predict(policy.observation(obs), deterministic=True)[0])
        if action.shape != (identity.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid deterministic action from {checkpoint.name}")
        return action

    run = record["run"]
    return predict, {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": choice["checkpoint_sha256"],
        "normalization_sha256": choice["normalization_sha256"],
        "normalization": policy.normalization,
        "task_sha256": task["task_sha256"],
        "parent_checkpoint_sha256": run["parent_checkpoint_sha256"],
        "parent_task_sha256": run["parent_task_sha256"],
        "training_seed": run["seed"],
        "training_commit": record.get("git_commit"),
        "stage_config_sha256": sha256_file(layout.file(STAGE_CONFIG_FILENAME)),
        "handoff_choice_sha256": sha256_file(choice_path),
        "deterministic": True,
    }
