"""Pair buoyancy and drag probes at the two open-water screen timesteps.

Use the native swimmer tasks and their hard stops. A reset passes only when
both simulations pass. Nothing here ranks checkpoints or certifies a model.
"""

from __future__ import annotations

import hashlib
import platform
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from environments.shared.config import get_git_commit, get_library_version
from environments.shared.file_io import read_json_object
from environments.shared.hold_timing import SWIM_TIMESTEPS_MS
from environments.shared.reporting.robustness import write_report
from environments.shared.reporting.robustness_suite import Suite, condition_fields
from environments.shared.reporting.robustness_summary import paired_change
from environments.shared.result_bundle import canonical_json_sha256, refuse_output_inside_run
from environments.shared.species_names import model_display_name
from environments.shared.swimmer_config import BEHAVIORS, EVAL_SEEDS, SPECIES, checkpoint_file

from .marine_plant import current_plant, plant_changes, plant_fingerprint
from .swim_saturation import action_saturation
from .swim_screen import DECISION_S, horizon_s, limits, recovery_metrics
from .swim_sensitivity import cases, perturb
from .train_marine import Task, _load_policy


def _validate(suite: Suite, controller: str, panel: str) -> list[int]:
    model = suite.model_id
    if model.species not in SPECIES or model.embodiment != "anatomical" or suite.stage not in BEHAVIORS:
        raise ValueError("Expected an anatomical swimmer and a marine behavior")
    if controller not in ("zero", "checkpoint") or controller not in suite.raw["controllers"]:
        raise ValueError("Unsupported swimmer controller")
    if suite.conditions.get("baseline") != {}:
        raise ValueError("An unmodified marine baseline is required")
    groups = condition_fields(model)
    for name, change in suite.conditions.items():
        if name == "baseline":
            continue
        if name not in groups or set(change) != {groups[name]}:
            raise ValueError(f"Unknown marine stress {name}")
        group = groups[name]
        factor = change[group]
        if type(factor) not in (int, float) or (group, factor) not in cases(model.species) or factor == 1:
            raise ValueError(f"Unsupported {name} multiplier {factor} for {model.species}")
    if suite.raw["conditions"] != suite.conditions or suite.raw["enabled"] != (len(suite.conditions) > 1):
        raise ValueError("Inconsistent swimmer stress settings")
    seeds = suite.panels.get(panel)
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds).intersection(EVAL_SEEDS):
        raise ValueError("Expected a marine panel with distinct seeds outside checkpoint screening")
    return seeds


def _controller(task: Task, checkpoint: Path | None, reserved: set[int]):
    if checkpoint is None:
        return None, {"implementation": "zero", "fixed_action": [0.0] * 4}
    # Inspect, load and hash the very same bytes. Only trusted archives may be opened.
    archive = checkpoint.read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    # Final and intermediate screens live alongside the archive and under its stem respectively.
    screen = (
        checkpoint.with_suffix("") if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    ) / "screen.json"
    if screen.exists():
        record = read_json_object(screen) or {}
        starts = record.get("seeds")
        if record.get("checkpoint_sha256") != digest or not isinstance(starts, list) or not starts:
            raise ValueError("Checkpoint and recorded swimmer screen disagree")
        if any(type(seed) is not int or seed in reserved for seed in starts):
            raise ValueError("Invalid or overlapping swimmer checkpoint screen seeds")
    model = _load_policy(archive, task)
    if getattr(model, "marine_decision_s", None) != DECISION_S:
        raise ValueError("Unexpected swimmer decision interval")
    if type(model.seed) is not int or model.seed < 0 or model.seed in reserved:
        raise ValueError("Unknown or overlapping swimmer training seed")
    with task.factory() as env:
        if model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError("Swimmer checkpoint observation or action space is incompatible")
    return model, {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "training_seed": model.seed,
        "deterministic": True,
    }


def _configure(task: Task, model, ms: int, change: dict) -> dict:
    original = plant_fingerprint(model, task.species)
    expected = [] if ms == SWIM_TIMESTEPS_MS[0] else ["options.timestep"]
    if model.opt.timestep != ms / 1000 or plant_changes(current_plant(task.species), original) != expected:
        raise ValueError("Unexpected marine plant before applying a stress")
    applied = original
    if change:
        ((group, factor),) = change.items()
        perturb(model, task.species, group, factor)
        applied = plant_fingerprint(model, task.species)
        field = "bodies.body_gravcomp" if group == "weight" else "dynamics_geoms.geom_fluid"
        if plant_changes(original, applied) != [field]:
            raise ValueError(f"Expected only the requested {group} stress")
    return {
        "timestep_ms": ms,
        "plant_sha256": applied["sha256"],
        "net_weight_N": float(-model.opt.gravity[2] * (model.body_mass @ (1 - model.body_gravcomp))),
        "multipliers": change,
    }


def _episode(env, task: Task, seed: int, policy) -> tuple[dict, dict]:
    obs, initial = env.reset(seed=seed)
    command = {key: value for key, value in initial.items() if key.startswith("target_")}
    command["push_vertical_N"] = getattr(env, "push", 0.0)
    draw = {
        "commands": command,
        "schedule_sha256": canonical_json_sha256(command),
        "reset_sha256": canonical_json_sha256([env.data.qpos.tolist(), env.data.qvel.tolist()]),
    }
    actions: list = []
    samples = []
    if not np.isfinite(obs).all():
        raise ValueError(f"Nonfinite swimmer reset at seed {seed}")
    for _ in range(env.max_steps):
        action = np.zeros(4, np.float32) if policy is None else np.asarray(policy.predict(obs, deterministic=True)[0])
        if action.shape != env.action_space.shape or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError(f"Invalid swimmer action at seed {seed}")
        obs, reward, terminated, truncated, info = env.step(action)
        if info["physics_failure"] or not (np.isfinite(obs).all() and np.isfinite(reward)):
            raise ValueError(f"Invalid swimmer physics at seed {seed}")
        actions.append(action)
        samples.append(info)
        if terminated or truncated:
            break
    else:
        raise ValueError(f"Incomplete swimmer simulation at seed {seed}")
    scored = [sample for sample in samples if sample.get("scored", True)]
    saturation = action_saturation(task.actions, actions)
    row = dict(
        success=info["is_success"],
        survived=bool(truncated),
        failures=[] if info["is_success"] else [info["first_failure"]],
        first_failure_s=info["first_failure_s"],
        elapsed_s=len(actions) * DECISION_S,
        peak_depth_error_m=info.get("peak_vertical_error_m", info["peak_vertical_m"]),
        peak_drift_m=info["peak_drift_m"],
        peak_tilt_deg=info["peak_tilt_deg"],
        scored_decisions=len(scored),
        within_limits_fraction=fmean(sample["within_limits"] for sample in scored) if scored else None,
        saturated_action=saturation["saturated_action"],
        saturated_action_fraction=saturation["saturated_action_fraction"],
    )
    if task.behavior == "follow_direction":
        row["mean_velocity_error_m_s"] = fmean(sample["velocity_error_m_s"] for sample in scored) if scored else None
    if task.behavior == "recover":
        row.update(recovery_metrics([initial, *samples]))
    return row, draw


def _roll(task: Task, name: str, change: dict, seeds: list[int], policy) -> tuple[list[dict], list[dict]]:
    rows, draws = [], []
    for ms in SWIM_TIMESTEPS_MS:
        with task.factory(timestep_s=ms / 1000) as env:
            settings = _configure(task, env.model, ms, change)
            for seed in seeds:
                row, draw = _episode(env, task, seed, policy)
                key = dict(condition=name, seed=seed, timestep_ms=ms, schedule_sha256=draw["schedule_sha256"])
                rows.append({**key, **row})
                draws.append({**key, **draw, **settings})
    return rows, draws


def _summarize(rows: list[dict], draws: list[dict], seeds: list[int], conditions: dict) -> dict:
    """Keep the two integrations together, including early failures in the denominator."""
    expected = {(name, seed, ms) for name in conditions for seed in seeds for ms in SWIM_TIMESTEPS_MS}
    data = {(row["condition"], row["seed"], row["timestep_ms"]): row for row in rows}
    settings = {(row["condition"], row["seed"], row["timestep_ms"]): row for row in draws}
    if (
        data.keys() != expected
        or settings.keys() != expected
        or len(rows) != len(expected)
        or len(draws) != len(expected)
    ):
        raise ValueError("Missing or duplicate swimmer trial")
    for (name, seed, ms), row in data.items():
        base = settings["baseline", seed, SWIM_TIMESTEPS_MS[0]]
        draw = settings[name, seed, ms]
        if (
            draw["reset_sha256"] != base["reset_sha256"]
            or draw["commands"] != base["commands"]
            or draw["schedule_sha256"] != base["schedule_sha256"]
            or row["schedule_sha256"] != base["schedule_sha256"]
        ):
            raise ValueError(f"Unpaired marine command or reset at seed {seed}")
    records: dict[str, dict] = {}
    baseline: set[int] = set()
    for name in sorted(conditions, key=lambda key: key != "baseline"):
        pairs = {seed: [data[name, seed, ms] for ms in SWIM_TIMESTEPS_MS] for seed in seeds}
        passed = {seed for seed, pair in pairs.items() if all(row["success"] for row in pair)}
        survived = sum(all(row["survived"] for row in pair) for pair in pairs.values())
        failures = Counter(reason for pair in pairs.values() for reason in {r for row in pair for r in row["failures"]})
        records[name] = {
            "episodes": len(seeds),
            "simulations": len(seeds) * len(SWIM_TIMESTEPS_MS),
            "successes": len(passed),
            "success_rate": len(passed) / len(seeds),
            "survived": survived,
            "survival_rate": survived / len(seeds),
            "failed_seeds": sorted(set(seeds) - passed),
            "failure_counts": dict(sorted(failures.items())),
            "timesteps": {
                f"{ms}ms": {
                    "successes": sum(data[name, seed, ms]["success"] for seed in seeds),
                    "mean_peak_depth_error_m": fmean(data[name, seed, ms]["peak_depth_error_m"] for seed in seeds),
                    "mean_peak_drift_m": fmean(data[name, seed, ms]["peak_drift_m"] for seed in seeds),
                    "mean_saturation": fmean(data[name, seed, ms]["saturated_action_fraction"] for seed in seeds),
                }
                for ms in SWIM_TIMESTEPS_MS
            },
        }
        if name == "baseline":
            baseline = passed
        else:
            records[name].update(paired_change(baseline, passed, len(seeds)))
    scores = {name: record["successes"] for name, record in records.items() if name != "baseline"}
    return {
        "diagnostic_only": True,
        "episodes": len(rows),
        "paired_resets": len(seeds),
        "conditions": records,
        "worst_conditions": sorted(name for name, score in scores.items() if score == min(scores.values())),
    }


def _markdown(summary: dict, manifest: dict) -> str:
    n = summary["paired_resets"]
    lines = [
        f"# {manifest['display_name']} · {manifest['stage'].replace('_', ' ').title()}",
        "",
        f"Swimming diagnostic · {manifest['controller']} · {manifest['panel']} · "
        f"{n} matched start{'s' if n != 1 else ''} · {summary['episodes']} simulations",
        "",
        "A start succeeds only if it passes both the 2 ms operating and 1 ms reference simulation. "
        "Changes and 95% bootstrap intervals compare paired starts with baseline. "
        "Small panels cannot establish equivalence."
        + (
            " Zero action is a simulator control, independent of any learned policy."
            if manifest["controller"] == "zero"
            else ""
        )
        + (" Baseline only. Additional stresses are disabled." if len(summary["conditions"]) == 1 else ""),
        "",
        "| Condition | 2 ms | 1 ms | Both | Survived both | Change (pp) | 95% interval (pp) | Failed starts |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in summary["conditions"].items():
        label, delta = "Baseline", "— | —"
        if name != "baseline":
            ((_, factor),) = manifest["suite"]["conditions"][name].items()
            label = f"{name.replace('_', ' ').capitalize()} × {factor:g}"
            low, high = row["success_delta_ci95_pp"]
            delta = f"{row['success_delta_pp']:+.1f} | {low:.1f} to {high:.1f}"
        steps = row["timesteps"]
        lines.append(
            f"| {label} | {steps['2ms']['successes']}/{n} | {steps['1ms']['successes']}/{n} | "
            f"{row['successes']}/{n} | {row['survived']}/{n} | {delta} | {row['failed_seeds'] or '—'} |"
        )
    lines += [
        "",
        "## Motion by timestep",
        "",
        "Means over all starts, including hard stops. Depth error is relative to the requested track. "
        "Saturation is the share of decisions at or above 99% of the command limit for the most saturated action in each trial.",
        "",
        "| Condition | Timestep | Peak depth error (m) | Peak drift (m) | Saturation |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in summary["conditions"].items():
        for step, metrics in row["timesteps"].items():
            lines.append(
                f"| {name.replace('_', ' ').capitalize()} | {step} | {metrics['mean_peak_depth_error_m']:.4f} | "
                f"{metrics['mean_peak_drift_m']:.4f} | {metrics['mean_saturation']:.1%} |"
            )
    return "\n".join(lines) + "\n"


def run_marine(
    suite: Suite,
    *,
    controller: str,
    panel: str,
    out_dir: Path | None = None,
    checkpoint: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate a swimmer panel and run it on fresh plants outside the training tree."""
    start = time.perf_counter()
    seeds = _validate(suite, controller, panel)
    if (checkpoint is not None) != (controller == "checkpoint"):
        raise ValueError("Only checkpoint replay requires a trusted marine checkpoint")
    if checkpoint is not None:
        checkpoint = checkpoint_file(checkpoint).resolve()
    if out_dir is None and not dry_run:
        raise ValueError("A new output directory is required for swimmer replay")
    if out_dir is not None:
        refuse_output_inside_run(out_dir, [checkpoint])
        if out_dir.exists():
            raise ValueError("Choose a new swimmer output directory")
        markers = ("settings.json", "screen.json", "batch.json")
        if any((parent / marker).is_file() for parent in out_dir.resolve().parents for marker in markers):
            raise ValueError("Choose an output directory outside the swimmer run")

    task = Task(suite.model_id.species, suite.stage)
    policy, source = _controller(task, checkpoint, {s for block in suite.panels.values() for s in block})
    plant = current_plant(task.species)
    protocol = {
        "schema": "mesozoic.robustness-marine/v1",
        **suite.model_id.record(),
        "stage": task.behavior,
        "panel": panel,
        "suite": suite.raw,
        "seeds": seeds,
        "plant_sha256": plant["sha256"],
        "timesteps_ms": SWIM_TIMESTEPS_MS,
        "decision_s": DECISION_S,
        "horizon_s": horizon_s(task.behavior),
        "limits": limits(task.species)._asdict(),
        **task.command_metadata,
    }
    packages = ["numpy", "gymnasium", "mujoco"]
    if policy is not None:
        packages.extend(["stable-baselines3", "torch"])
    manifest = {
        **protocol,
        "display_name": model_display_name(suite.model_id),
        "diagnostic_only": True,
        "protocol_sha256": canonical_json_sha256(protocol),
        "controller": controller,
        "source": source,
        "git_commit": get_git_commit(),
        "python": platform.python_version(),
        "library": get_library_version(),
        "dependencies": {package: version(package) for package in packages},
        "plant": plant,
        "episodes": len(seeds) * len(suite.conditions) * len(SWIM_TIMESTEPS_MS),
    }
    if dry_run:
        return manifest

    trials = [_roll(task, name, change, seeds, policy) for name, change in suite.conditions.items()]
    rows = [dict(row, controller=controller) for batch, _ in trials for row in batch]
    draws = [draw for _, batch in trials for draw in batch]
    summary = _summarize(rows, draws, seeds, suite.conditions)
    manifest["runtime_s"] = time.perf_counter() - start
    summary.update({key: manifest[key] for key in ("runtime_s", "protocol_sha256", "controller", "panel")})
    assert out_dir is not None
    write_report(out_dir, manifest, rows, draws, summary, markdown=_markdown(summary, manifest))
    return manifest
