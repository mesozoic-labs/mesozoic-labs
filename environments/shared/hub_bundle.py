"""Verify portable SB3 certification runs without deserializing a policy or its normalizer."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .ancestors import ANCESTOR_COPIED_FILES, AncestorReuseError, CertifiedAncestor, find_certified_ancestor
from .config import load_stage_config, read_recorded_stage_config, recorded_hyperparameters_sha256
from .curriculum.gate_schema import declared_certification_seeds
from .file_io import read_json_object
from .model_id import ModelId
from .plant_contract import current_plant_identity, validate_recorded_identity
from .replication import _recorded_training_seed, _recovery_profile
from .result_bundle import (
    ANCESTOR_RECORD_NAME,
    ANCESTORS_DIRNAME,
    load_provenance,
    sha256_file,
    validate_result_bundle,
)
from .run_archive import relative_path
from .run_layout import RunLayout, stage_file
from .run_tree import CERTIFY, run_placement_error
from .stage_manifest import StageEntry, load_stage_manifest, resolve_stage_key, stage_dirname
from .task_fingerprint import (
    TaskFingerprintError,
    read_checkpoint_task_fingerprint,
    stage_task_fingerprint,
    validate_checkpoint_lineage,
    validate_recorded_task,
)


def validate_run_id(name: object) -> str:
    """Require a single, portable run ID with room for the archive extension."""
    if not isinstance(name, str) or name == "auto" or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,249}", name):
        raise ValueError(f"Unsafe or reserved run ID: {name!r}")
    return name


def _audit(run: Path, model: ModelId) -> dict[str, Any]:
    """Check the tree before any record reader can follow a link."""
    if run.is_symlink() or not run.is_dir():
        raise ValueError(f"Expected a local run directory: {run}")
    for path in run.rglob("*"):
        relative_path(path.name)
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unsafe artifact in {run}: {path}")
    record = load_provenance(run)
    RunLayout(run, record).require_training_layout(managed=True)
    if record.get("run_id") != validate_run_id(run.name):
        raise ValueError(f"Expected original run ID as folder name: {run}")
    if record.get("run_kind") != CERTIFY or record.get("backend") != "stable-baselines3":
        raise ValueError(f"Expected a Stable-Baselines3 certification run: {run}")
    if problem := run_placement_error(run, model, provenance=record):
        raise ValueError(problem)
    validate_result_bundle(run, require_complete=True)
    validate_recorded_identity(record.get("plant_identity"), current_plant_identity(model), artifact=str(run))
    return record


def _trained_stage(run: Path, model: ModelId, entry: StageEntry, parent: CertifiedAncestor | None) -> CertifiedAncestor:
    """Apply the trainer's reuse rules and verify the task embedded in the SB3 ZIP."""
    config = load_stage_config(model, entry.reference)
    plant = current_plant_identity(model)
    task = stage_task_fingerprint(model, entry.reference, stage_config=config, plant_identity=plant)
    try:
        node = find_certified_ancestor(
            run,
            model_id=model,
            entry=entry,
            current_task_sha256=task["task_sha256"],
            plant_identity=plant,
            current_gate_config=config["curriculum_kwargs"],
            parent_model_sha256=parent.model_sha256 if parent else None,
            follow_records=False,
        )
        validate_recorded_task(
            read_checkpoint_task_fingerprint(node.model_zip),
            task,
            mode="resume_same_stage",
            artifact=str(node.model_zip),
        )
        validate_checkpoint_lineage(node.model_zip, load_stage_manifest(model), entry.reference)
    except (AncestorReuseError, TaskFingerprintError) as exc:
        raise ValueError(f"Cannot reuse {run.name}/{entry.id}: {exc}") from exc
    if node.stage_dir.name != stage_dirname(model, entry.reference):
        raise ValueError(f"Expected current stage layout: {node.stage_dir}")
    return node


def _check_copy(run: Path, node: CertifiedAncestor) -> None:
    """A copied record names the original run. Its old machine's path is never a download source."""
    folder = run / ANCESTORS_DIRNAME / node.stage_id
    raw = read_json_object(folder / ANCESTOR_RECORD_NAME) or {}
    source = raw.get("source_run_dir")
    if not isinstance(source, str) or Path(source).name != node.run_id or ".." in Path(source).parts:
        raise ValueError(f"Invalid ancestor source for {folder}")
    for name in ANCESTOR_COPIED_FILES:
        copied = folder / name
        original = stage_file(node.stage_dir, name)
        if copied.exists() != original.exists() or (copied.exists() and sha256_file(copied) != sha256_file(original)):
            raise ValueError(f"Ancestor record disagrees with {node.run_id}: {copied}")


def verify_release(run_dir: Path) -> tuple[list[Path], CertifiedAncestor]:
    """Return verified sibling runs in parent-first order and the certified target.

    A provisional seed count is retained in the seal. Reuse requires a passing
    gate for this run, independent of replication by other training seeds.
    """
    run = Path(run_dir).absolute()
    if len(run.parts) < 5 or run.parent.name not in ("ppo", "sac") or run.resolve() != run:
        raise ValueError("Expected <species>/<embodiment>/<algorithm>/<run_id> in a local certification tree")
    model = ModelId(run.parents[2].name, run.parents[1].name)
    record = _audit(run, model)
    manifest = load_stage_manifest(model)
    target = resolve_stage_key(model, record["target_deliverable"])

    # record_ancestor always records the original trainer, even for a stage
    # inherited through a third run. This bounds traversal to the target chain.
    sources: dict[Path, dict[str, Any]] = {}
    ancestors = record.get("ancestors", {})
    for entry in manifest.ancestors(target.id):
        if entry.key in ancestors:
            sibling = run.parent / validate_run_id(ancestors[entry.key]["run_id"])
            if sibling == run:
                raise ValueError(f"Self-referencing ancestor in {run}")
            if sibling not in sources:
                sources[sibling] = _audit(sibling, model)
    sources[run] = record

    nodes: dict[str, CertifiedAncestor] = {}
    for source, provenance in sources.items():
        copied = provenance.get("ancestors", {})
        trained = provenance["selected_checkpoints"]
        source_target = resolve_stage_key(model, provenance["target_deliverable"])
        chain = manifest.chain_for(source_target.id)
        keys = {entry.key for entry in chain}
        if set(copied) | set(trained) != keys or set(copied) & set(trained) or source_target.key not in trained:
            raise ValueError(f"Expected exactly the recorded target and its prerequisite stages: {source}")
        parent = None
        for entry in chain:
            if entry.key in copied:
                node = nodes.get(entry.id)
                if node is None or node.run_id != copied[entry.key]["run_id"]:
                    raise ValueError(f"Inconsistent {entry.id} ancestor in {source}")
                _check_copy(source, node)
            else:
                node = _trained_stage(source, model, entry, parent)
                selected = trained[entry.key]
                if (node.model_zip, node.normalization_path) != (
                    source / selected["model_path"],
                    source / selected["normalization_path"],
                ):
                    raise ValueError(f"Current handoff differs from the sealed pair for {source}/{entry.id}")
                nodes[entry.id] = node
            parent = node
    return list(sources), nodes[target.id]


def validate_replicates(nodes: list[CertifiedAncestor]) -> int:
    """Check the selected, already verified targets and return today's required seed count.

    Apply the replication rules only to these runs. Scanning the whole log tree
    could count an unpublished sibling, or hide one of two runs of the same seed.
    """
    if not nodes:
        raise ValueError("A release needs at least one certified target")
    first = nodes[0]
    model = ModelId.from_record(first.verdict)
    config = load_stage_config(model, first.stage_id)
    required = declared_certification_seeds(config["curriculum_kwargs"], stage=first.stage_id)
    if len(nodes) == 1:
        return required

    seeds: set[int] = set()
    run_ids: set[str] = set()
    expected = None
    for node in nodes:
        provenance = load_provenance(node.source_run_dir)
        saved = read_recorded_stage_config(node.stage_dir) or {}
        seed = _recorded_training_seed(saved)
        if seed is None or seed != provenance["training_seed"]:
            raise ValueError(f"Missing or inconsistent training seed for {node.run_id}")
        if seed in seeds or node.run_id in run_ids:
            raise ValueError(f"Duplicate training seed or run ID: {seed}, {node.run_id}")
        seeds.add(seed)
        run_ids.add(node.run_id)
        recipe = recorded_hyperparameters_sha256(saved)
        if not recipe or recipe != recorded_hyperparameters_sha256({**saved, "run": {}}):
            raise ValueError(f"Missing or inconsistent training recipe for {node.run_id}")
        profile = None
        if node.stage_id == "recover":
            profile = _recovery_profile(node.stage_dir, model, node.task_sha256)
            if profile is None:
                raise ValueError(f"Missing or invalid recovery profile for {node.run_id}")
        identity = (
            node.source_run_dir.parent,
            ModelId.from_record(provenance),
            provenance["algorithm"],
            provenance["plant_identity"],
            node.stage_id,
            node.task_sha256,
            node.gate_sha256,
            recipe,
            profile,
        )
        if expected is not None and identity != expected:
            raise ValueError(f"Replicates must be sibling runs of the same recipe: {node.run_id}")
        expected = identity
    return required
