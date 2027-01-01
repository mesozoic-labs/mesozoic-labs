"""Read-only diagnostics for a land Hold checkpoint or a preview of the full handoff selection.

Run with python -m environments.shared.scripts.hold_stability_report --help.
Only load trusted local policies and their own frozen VecNormalize statistics.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import load_stage_config
from ..curriculum.stance_gate_v2 import StanceV2Thresholds
from ..file_io import sha256_file
from ..model_id import ModelId
from ..plant_contract import current_plant_identity
from ..reporting.formatting import json_safe_metrics
from ..reporting.handoff_choice import choose_stance_heading_handoff, hold_stability_tiebreak
from ..reporting.stance_report import SpawnYaw, _load_policy, run_panel
from ..species_names import add_model_arguments, parsed_model_id
from ..species_registry import env_class
from ..task_fingerprint import read_checkpoint_task_fingerprint, stage_task_fingerprint, validate_recorded_task


def measure_pair(
    model_id: ModelId,
    model: Path,
    vecnorm: Path,
    *,
    seed: int,
    episodes: int,
) -> dict[str, Any]:
    """Replay at zero yaw. This diagnostic cannot select, certify or modify a checkpoint."""
    if seed < 0 or episodes < 1:
        raise ValueError("Expected a nonnegative first reset and a positive episode count")
    config = load_stage_config(model_id, "hold")
    env_kwargs = config["env_kwargs"]
    plant = current_plant_identity(model_id)
    task = stage_task_fingerprint(model_id, "hold", env_kwargs=env_kwargs, plant_identity=plant)
    validate_recorded_task(read_checkpoint_task_fingerprint(model), task, mode="resume_same_stage", artifact=model.name)
    thresholds = StanceV2Thresholds.from_curriculum(config["curriculum_kwargs"])
    horizon = int(env_kwargs.get("max_episode_steps", 1000))
    checkpoint_digest, norm_digest = sha256_file(model), sha256_file(vecnorm)
    predict, _ = _load_policy(str(model), str(vecnorm), lambda: env_class(model_id)(**env_kwargs), plant_identity=plant)
    panel = run_panel(
        model_id,
        predict=predict,
        episodes=episodes,
        seed=seed,
        settle_steps=thresholds.settle_steps,
        horizon=horizon,
        env_kwargs=env_kwargs,
        plant_identity=plant,
        floor_truth=True,
        spawn_yaw=SpawnYaw(0.0, whole_scene=True),
        measure_stability=True,
    )
    rows = []
    for episode, metrics in zip(panel["episodes"], panel["stance_metrics"], strict=True):
        row = {k: episode[k] for k in ("seed", "length", "reached_horizon", "terminated")}
        if row["reached_horizon"]:
            row.update(episode.get("biped_hold") or episode.get("quadruped_hold") or {})
            row.update(
                window_displacement_m=metrics.window_displacement_m,
                max_foot_slide_m=metrics.max_foot_slide_m,
                min_foot_load_share_windowed=metrics.min_foot_load_share_windowed,
            )
        rows.append(row)
    summary, _ = hold_stability_tiebreak(rows)
    return {
        "schema": "hold_stability/v1",
        "diagnostic_only": True,
        **model_id.record(),
        "task_sha256": task["task_sha256"],
        "checkpoint_sha256": checkpoint_digest,
        "normalization_sha256": norm_digest,
        "yaw_deg": 0,
        "horizon": horizon,
        "settle_steps": thresholds.settle_steps,
        "control_dt": panel["measurement"]["dt"],
        "scale": panel["hold_scale"],
        "summary": summary,
        "terminations": panel["terminations"],
        "episodes": rows,
    }


def preview_selection(model_id: ModelId, directory: Path) -> dict[str, Any]:
    """Use the normal disjoint six-heading selection panel without writing handoff_choice.json."""
    finals = list(directory.glob("*_final.zip"))
    if len(finals) > 1:
        raise ValueError("Expected one stage's checkpoint directory")
    result = choose_stance_heading_handoff(
        model_id,
        "hold",
        stage_config=load_stage_config(model_id, "hold"),
        model_dir=directory,
        final_stem=finals[0].with_suffix("") if finals else None,
        stability_first=True,
        preview=True,
    )
    if result is None:
        raise ValueError("No complete model and VecNormalize pair in that directory")
    return {"diagnostic_only": True, "selection_preview": result}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pair", nargs=2, type=Path, metavar=("MODEL", "VECNORM"), help="Report one frozen pair")
    modes.add_argument("--selection-dir", type=Path, help="Preview eligible Hold pairs on the full selection grid")
    parser.add_argument("--seed", type=int, help="First diagnostic reset for --pair (default 5042)")
    parser.add_argument("--episodes", type=int, help="Diagnostic resets for --pair (default 40)")
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)
    try:
        if args.selection_dir is not None:
            if args.seed is not None or args.episodes is not None:
                parser.error("Selection uses the stage's fixed panel. --seed and --episodes apply only to --pair.")
            report = preview_selection(model_id, args.selection_dir)
        else:
            report = measure_pair(
                model_id,
                args.pair[0],
                args.pair[1],
                seed=5042 if args.seed is None else args.seed,
                episodes=40 if args.episodes is None else args.episodes,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(json_safe_metrics(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
