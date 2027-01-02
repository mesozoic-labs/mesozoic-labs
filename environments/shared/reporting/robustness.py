"""Paired simulation diagnostics outside the selection, certification and publication paths."""

from __future__ import annotations

import json
import math
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ..command_tracking_panel import zero_action_predict
from ..config import get_git_commit, get_library_version, load_stage_config
from ..file_io import atomic_write_csv, atomic_write_json, atomic_write_text, sha256_file
from ..plant_contract import current_plant_identity
from ..result_bundle import canonical_json_sha256, refuse_output_inside_run
from ..robot_hardware import resolve_hardware
from ..run_layout import RunLayout
from ..species_names import curriculum_model_ids, model_display_name
from ..task_fingerprint import stage_task_fingerprint
from .robustness_physics import joint_zero_offsets
from .robustness_rollout import guide_action, roll_condition
from .robustness_suite import Suite, load_suite, plan_panel
from .robustness_summary import render_summary, summarize

SCHEMA = "mesozoic.robustness-report/v1"


def _check_pairs(suite: Suite, seeds: list[int], draws: list[dict[str, Any]]) -> None:
    """Refuse a different command, secondary intervention or missing draw on any paired reset."""
    index = {(draw["condition"], draw["seed"]): draw for draw in draws}
    expected = {(name, seed) for name in suite.conditions for seed in seeds}
    if index.keys() != expected or len(draws) != len(expected):
        raise ValueError("Incomplete or duplicate physics draws")
    for seed in seeds:
        reference = index["baseline", seed]
        for name, change in suite.conditions.items():
            target = {**reference, "condition": name, **change}
            actual = index[name, seed]
            if "delay_ms" in change:
                target["delay_steps"] = round(change["delay_ms"] / (1000 * reference["physics_dt_s"]))
            if "payload_kg" in change:
                target["total_mass_kg"] += change["payload_kg"]
            if "mass_scale" in change:
                target["total_mass_kg"] *= change["mass_scale"]
            if "joint_zero_deg" in change:
                target["joint_zero_offsets_rad"] = joint_zero_offsets(
                    seed, len(reference["joint_zero_offsets_rad"]), change["joint_zero_deg"]
                ).tolist()
            if target.keys() != actual.keys():
                raise ValueError(f"Unpaired physics fields in {name}, seed {seed}")
            for key, value in target.items():
                match = (
                    math.isclose(value, actual[key], rel_tol=1e-12, abs_tol=1e-12)
                    if isinstance(value, float)
                    else value == actual[key]
                )
                if not match:
                    raise ValueError(f"Unpaired {key} in {name}, seed {seed}")


def write_report(
    out_dir: Path,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    draws: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    markdown: str | None = None,
) -> None:
    """Write one complete diagnostic panel. Lists in the episode table use pipe separators."""
    # The manifest is the completion marker. Never merge files with an earlier run.
    if markdown is None:
        markdown = render_summary(summary, manifest)
    records = "".join(json.dumps(draw, allow_nan=False, sort_keys=True) + "\n" for draw in draws)
    out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_text(out_dir / "draws.jsonl", records)
    atomic_write_csv(
        out_dir / "episodes.csv",
        list(rows[0]),
        ({k: "|".join(v) if k in ("failures", "over_rating_drives") else v for k, v in row.items()} for row in rows),
    )
    atomic_write_json(out_dir / "summary.json", summary, allow_nan=False)
    atomic_write_text(out_dir / "summary.md", markdown)
    manifest["files"] = {
        name: sha256_file(out_dir / name) for name in ("draws.jsonl", "episodes.csv", "summary.json", "summary.md")
    }
    atomic_write_json(out_dir / "manifest.json", manifest, allow_nan=False)


def _fixed_trial(identity: Any, config: dict, plan: Any, name: str, change: dict, controller: str) -> tuple:
    # Construct the zero controller in the worker. No checkpoint or closure is pickled.
    predict = zero_action_predict(identity.action_dim) if controller == "zero" else None
    return roll_condition(identity, config, plan, name, change, predict)


def run_suite(
    suite_path: Path | Suite,
    *,
    controller: str,
    panel: str,
    out_dir: Path | None = None,
    stage_dir: Path | None = None,
    dry_run: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Validate inputs, then write a complete matched panel. Dry runs only return the plan."""
    start = time.perf_counter()
    suite = suite_path if isinstance(suite_path, Suite) else load_suite(suite_path)
    if suite.model_id not in curriculum_model_ids():
        raise ValueError("The land evaluator requires a registered land model")
    if controller not in suite.raw["controllers"]:
        raise ValueError(f"Unsupported controller {controller} for {suite.model_id}")
    if (controller == "checkpoint") != (stage_dir is not None):
        raise ValueError("Pass --stage-dir only and always with --controller checkpoint")
    if workers < 1 or (controller == "checkpoint" and workers != 1):
        raise ValueError("Use a positive worker count. Checkpoint replay requires a single worker")
    if out_dir is None and not dry_run:
        raise ValueError("A new --out-dir is required for replay")
    if out_dir is not None:
        protected = [RunLayout.for_stage(stage_dir).run_dir] if stage_dir is not None else []
        refuse_output_inside_run(out_dir, protected_dirs=protected)
        if out_dir.exists():
            raise ValueError(f"Choose a new output directory. Already exists: {out_dir}")

    model_id, stage = suite.model_id, suite.stage
    config = load_stage_config(model_id, stage)
    plan, exposure = plan_panel(suite, panel, config)
    seeds = list(plan.seeds)
    identity = current_plant_identity(model_id)
    task = stage_task_fingerprint(model_id, stage, stage_config=config, plant_identity=identity)
    hardware = resolve_hardware(model_id, identity.physics_revision)
    if model_id.embodiment == "robot" and hardware is None:
        raise ValueError("No matching robot drive rating profile")
    predict = None
    if stage_dir is not None:
        from .robustness_policy import load_policy

        reserved = {s for block in suite.panels.values() for s in block}
        predict, source = load_policy(stage_dir, model_id, stage, config, identity, reserved)
    elif controller == "zero":
        predict = zero_action_predict(identity.action_dim)
        source = {"implementation": "zero", "fixed_action": [0.0] * identity.action_dim}
    else:
        action, implementation = guide_action(identity, config)
        source = {"implementation": implementation, "fixed_action": action.tolist()}

    protocol = {
        "schema": SCHEMA,
        "suite": suite.raw,
        "panel": panel,
        "seeds": seeds,
        "task_sha256": task["task_sha256"],
        "thresholds": config["curriculum_kwargs"],
        "hardware_digest": hardware.digest if hardware else None,
    }
    packages = ["numpy", "gymnasium", "mujoco"]
    if controller == "checkpoint":
        packages.extend(["stable-baselines3", "torch"])
    manifest = {
        **protocol,
        **model_id.record(),
        "stage": stage,
        "display_name": model_display_name(model_id),
        "diagnostic_only": True,
        "protocol_sha256": canonical_json_sha256(protocol),
        "git_commit": get_git_commit(),
        "python": platform.python_version(),
        "library": get_library_version(),
        "dependencies": {package: version(package) for package in packages},
        "plant": identity.to_dict(),
        "evaluation": task["env"],
        "commands": task["command"],
        "controller": controller,
        "source": source,
        "planned_exposure": exposure,
        "episodes": len(seeds) * len(suite.conditions),
        "workers": min(workers, len(suite.conditions)),
    }
    if dry_run:
        return manifest

    # Keep each condition in one environment. Worker return order is the declared order.
    if workers == 1:
        trials = [
            roll_condition(identity, config, plan, name, change, predict) for name, change in suite.conditions.items()
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=manifest["workers"], mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = [
                pool.submit(_fixed_trial, identity, config, plan, name, change, controller)
                for name, change in suite.conditions.items()
            ]
            trials = [job.result() for job in jobs]
    rows = [dict(row, controller=controller) for batch, _ in trials for row in batch]
    draws = [draw for _, batch in trials for draw in batch]
    _check_pairs(suite, seeds, draws)
    summary = summarize(rows, seeds, list(suite.conditions))
    summary["runtime_s"] = manifest["runtime_s"] = time.perf_counter() - start
    summary["protocol_sha256"] = manifest["protocol_sha256"]
    summary["controller"] = controller
    summary["panel"] = panel
    assert out_dir is not None
    write_report(out_dir, manifest, rows, draws, summary)
    return manifest
