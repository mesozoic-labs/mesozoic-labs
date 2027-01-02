"""Certify one swimming behavior and resolve its prerequisite from trusted PPO runs.

The ordinary swimmer trainer ranks checkpoints inside the stage directory. Only
the selected policy is tested on the held-out panel. The outer run is committed
last and is the only source of certified ancestors. Never load policies to scan
siblings or read a Drive summary.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from environments.shared import swimmer_config
from environments.shared.behaviors import predecessor as predecessor
from environments.shared.file_io import (
    atomic_copy,
    atomic_write_json,
    atomic_write_text,
    read_json_object,
    sha256_hex,
)
from environments.shared.model_id import ModelId
from environments.shared.motion import swim_certificate, swim_gate
from environments.shared.run_tree import CERTIFY, SCREEN, refuse_run_id_of_another_tree, run_tree_name
from environments.shared.stage_manifest import standard_stages
from notebook_support.sb3 import marine_training

if TYPE_CHECKING:
    from environments.shared.live_progress import ProgressObserver
    from environments.shared.motion.train_marine import Task
    from notebook_support.sb3.session import TrainingConfig

GATE_KIND = swim_gate.GATE_KIND
_STAGES = {entry.id: entry for entry in standard_stages(config_file="swim.toml")}


def stage_dir(run: Path, behavior: str) -> Path:
    return run / "stages" / f"{_STAGES[behavior].position:02d}_{behavior}"


def checkpoint(run: Path) -> Path:
    return run / "policy.zip"


def screen_config(config: TrainingConfig, parent: Path | None = None) -> TrainingConfig:
    return replace(
        config,
        mode="train",
        run_kind=SCREEN,
        run_id="",
        trunk_from="auto",
        checkpoint_path=str(checkpoint(parent)) if parent else "",
    )


def validate(config: TrainingConfig) -> None:
    if config.run_kind != CERTIFY or config.mode not in ("train", "preflight"):
        raise ValueError("Swimming certification requires RUN_KIND = certify and train or preflight mode.")
    if config.checkpoint_path or config.allow_plant_change:
        raise ValueError("Use RUN_KIND = screen for CHECKPOINT_PATH or ALLOW_PLANT_CHANGE.")
    marine_training.validate(screen_config(config))
    if config.run_id:
        swim_certificate.run_id(config.run_id)
    parent = predecessor(config.behavior)
    if config.trunk_from not in ("", "auto"):
        if not parent or swim_certificate.run_id(config.trunk_from) == config.run_id:
            raise ValueError("TRUNK_FROM must name a different prerequisite run. Hold starts from scratch.")
    elif parent and not config.trunk_from:
        raise ValueError(f"Use TRUNK_FROM = auto or the run ID of a certified {parent} policy.")
    if set(swim_gate.SEEDS).intersection([config.seed, *map(int, config.eval_seeds.split())]):
        raise ValueError("SEED and EVAL_SEEDS must be separate from the held-out swimming panel.")


def _tree(log_base: Path, model: ModelId) -> Path:
    tree = model.path(log_base.resolve()) / run_tree_name("ppo", run_kind=CERTIFY)
    if tree.resolve() != tree:
        raise ValueError("A model's certification directory must not be a link.")
    return tree


def verify(run: Path, model: ModelId, behavior: str, *, plant: str | None = None) -> dict:
    """Verify the full chain and its selected bytes. Drive readers can omit live plant matching."""
    if run.parts[-4:-1] != (model.species, model.embodiment, "ppo"):
        raise ValueError("Unexpected swimming run location")
    data = swim_certificate.read_evidence(run, model, behavior)
    if data["passed"] and sha256_hex(swim_certificate.artifact(checkpoint(run))) != data["checkpoint_sha256"]:
        raise ValueError(f"Invalid selected checkpoint in {run}")
    if plant is not None and data.get("plant_sha256") != plant:
        raise ValueError(f"Swimming plant has changed since {run.name}")
    previous = predecessor(behavior)
    parent = data.get("parent")
    if previous:
        if not isinstance(parent, dict):
            raise ValueError(f"Missing {previous} prerequisite")
        source = run.parent / swim_certificate.run_id(parent.get("run_id", ""))
        ancestor = verify(source, model, previous, plant=data["plant_sha256"])
        if not ancestor["passed"] or parent != swim_certificate.lineage(ancestor):
            raise ValueError(f"Invalid {previous} handoff to {run.name}")
    elif parent is not None:
        raise ValueError("Hold must start from scratch.")
    return data


def _eligible(tree: Path, model: ModelId, behavior: str, plant: str) -> Iterator[tuple[Path, dict]]:
    if tree.is_dir():
        for run in sorted(tree.iterdir(), reverse=True):
            if not run.is_dir() or run.is_symlink():
                continue
            try:
                data = verify(run, model, behavior, plant=plant)
            except (ValueError, OSError):
                continue
            if data["passed"]:
                yield run, data


def resolve(log_base: Path, config: TrainingConfig) -> Path | None:
    """Resolve only a compatible, passed immediate parent. No silent scratch fallback."""
    validate(config)
    required = predecessor(config.behavior)
    if not required:
        return None
    from environments.shared.motion.marine_plant import current_plant

    model = ModelId(config.species, config.embodiment)
    tree = _tree(log_base, model)
    plant = current_plant(config.species)["sha256"]
    if config.trunk_from == "auto":
        for source, _ in _eligible(tree, model, required, plant):
            return source
    else:
        source = tree / config.trunk_from
        if verify(source, model, required, plant=plant)["passed"]:
            return source
    raise ValueError(f"{config.behavior} requires a certified {required} run in {tree}. Train {required} first.")


def train(
    root: Path,
    log_base: Path,
    config: TrainingConfig,
    *,
    parent: Path | None,
    in_colab: bool,
    on_progress: ProgressObserver | None = None,
) -> Path:
    """Train one stage, independently judge its selection and publish the handoff atomically."""
    from environments.shared.motion.marine_plant import current_plant
    from environments.shared.motion.train_marine import Task

    validate(config)
    task = Task(config.species, config.behavior)
    model = task.model_id
    tree = _tree(log_base, model)
    plant = current_plant(config.species)["sha256"]
    prerequisite = predecessor(config.behavior)
    lineage = None
    if prerequisite:
        if parent is None or parent.parent != tree or config.trunk_from not in ("auto", parent.name):
            raise ValueError(f"Expected a certified {prerequisite} run in {tree}.")
        ancestor = verify(parent, model, prerequisite, plant=plant)
        if not ancestor["passed"]:
            raise ValueError(f"Uncertified {prerequisite} checkpoint")
        lineage = swim_certificate.lineage(ancestor)
    elif parent is not None:
        raise ValueError("Hold must start from scratch.")

    run = tree / (config.run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    refuse_run_id_of_another_tree(config.run_id, algorithm="ppo", run_dir=run)
    run.mkdir(parents=True, exist_ok=False)
    raw = stage_dir(run, config.behavior)
    marine_training.train(
        root,
        log_base,
        screen_config(config, parent),
        in_colab=in_colab,
        output=raw,
        on_progress=on_progress,
        reset_timesteps=parent is not None,
    )
    settings = read_json_object(raw / "settings.json") or {}
    if (
        settings.get("parent_checkpoint_sha256") != (lineage and lineage["checkpoint_sha256"])
        or settings.get("parent_behavior") != prerequisite
        or settings.get("initial_decisions") != 0
        or (parent is not None and settings.get("reset_num_timesteps") is not True)
        or not model.matches(settings)
        or settings.get("behavior") != config.behavior
        or settings.get("seed") != config.seed
        or settings.get("plant", {}).get("sha256") != plant
    ):
        raise ValueError("The trained model or parent changed after preflight.")
    return _finish(run, config, task, plant, lineage)


def _finish(run: Path, config: TrainingConfig, task: Task, plant: str, lineage: dict | None) -> Path:
    """Publish only after the selected archive, evidence and report agree."""
    raw = stage_dir(run, config.behavior)
    summary = read_json_object(raw / "reports" / "summary.json")
    progress = read_json_object(raw / "progress.json")
    if not summary or not progress or progress.get("state") != "complete":
        raise ValueError("The swimming screen did not finish.")
    selected = summary.get("selected")
    gate = None
    if selected is not None:
        print(f"Evaluating {config.behavior} on {len(swim_gate.SEEDS)} paired held-out starts.", flush=True)
        path = swim_certificate.artifact(Path(selected["checkpoint"]).absolute())
        if path.parent not in (raw, raw / "checkpoints") or sha256_hex(path) != selected["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint is outside the stage or changed during selection.")
        gate = swim_gate.evaluate(task, path, raw / "gate", workers=config.eval_workers)
        if (
            gate["checkpoint_sha256"] != selected["checkpoint_sha256"]
            or gate["plant_sha256"] != plant
            or not task.model_id.matches(gate)
            or gate["behavior"] != config.behavior
        ):
            raise ValueError("The gate evaluated a different checkpoint, plant or behavior.")
    passed = gate is not None and swim_gate.passes(gate, config.behavior)
    if passed and selected is not None:
        atomic_copy(path, checkpoint(run))
        if sha256_hex(checkpoint(run)) != selected["checkpoint_sha256"]:
            raise ValueError("The selected checkpoint changed during handoff.")
    identity = {
        "schema": swim_certificate.SCHEMA,
        **task.model_id.record(),
        "run_id": run.name,
        "behavior": config.behavior,
        "run_kind": CERTIFY,
        "algorithm": "PPO",
        "seed": config.seed,
        "steps": progress["total_decisions"],
    }
    # Compare distinct training seeds only when the recipe, ranking panel,
    # model, behavior, plant and selected parent checkpoint agree.
    recipe = {
        "timesteps": marine_training.timestep_budget(config),
        "checkpoint_every": config.checkpoint_interval,
        "mechanical_work_weight": swimmer_config.mechanical_work_weight(config.species, config.behavior),
    }
    selection_seeds = list(map(int, config.eval_seeds.split()))
    required = swimmer_config.certification_seeds(config.species, config.behavior)
    verdict = {
        **identity,
        "date": datetime.now().date().isoformat(),
        "plant_sha256": plant,
        "parent": lineage,
        "recipe": recipe,
        "selection_seeds": selection_seeds,
        "checkpoint_sha256": selected["checkpoint_sha256"] if selected else None,
        "gate": gate,
        "passed": passed,
    }
    seeds = {
        row["seed"]
        for _, row in _eligible(run.parent, task.model_id, config.behavior, plant)
        if swim_certificate.same_recipe(row, verdict)
    }
    if passed:
        seeds.add(config.seed)
    status = swim_certificate.status(passed, len(seeds), required)
    verdict.update(
        {
            "passing_seeds": sorted(seeds),
            "certification_seeds": required,
            "replicated": status == "replicated",
            "certification_status": status,
        }
    )
    reports = run / "reports"
    reports.mkdir()
    heading = f"Gate passed ({status})" if passed else "Gate failed" if gate else "No eligible checkpoint"
    score = f"{gate['passed_both']}/{len(swim_gate.SEEDS)} paired starts passed." if gate else ""
    message = (
        f"# {task.species} · {task.behavior}\n\n**{heading}**. {score}\n\n"
        f"{swim_gate.CRITERIA[config.behavior]}\n\n"
        f"Passing training seeds for this task and parent at run time: {len(seeds)} of {required} required for replication.\n\n"
        f"Parent run: {lineage['run_id'] if lineage else 'none'}. "
        f"[Checkpoint selection and training plots](../{raw.relative_to(run).as_posix()}/reports/summary.md)\n"
    )
    atomic_write_text(reports / "summary.md", message)
    atomic_write_json(
        reports / "summary.json", {**summary, **identity, "screen_only": False, "passed": passed}, allow_nan=False
    )
    atomic_write_json(run / "progress.json", {**progress, **identity, "passed": passed}, allow_nan=False)
    atomic_write_json(run / "certification.json", verdict, allow_nan=False)
    atomic_write_json(run / "run.json", {**identity, "certificate_sha256": sha256_hex(run / "certification.json")})
    return run
