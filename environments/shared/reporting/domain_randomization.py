"""Read training randomization from archived settings and completed training episodes only.

Never infer an old range from a current recipe or mix in evaluation-only robustness trials.
The report works without SB3, live environments or trusted checkpoints.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import read_recorded_stage_config
from ..episode_physics import EPISODE_PHYSICS_ENV_KEYS
from ..file_io import read_json_object
from ..model_id import ModelId
from ..randomization_record import DRAW_COLUMN, nonnegative, training_randomization
from ..run_layout import TRAIN_EPISODES_FILENAME, RunLayout, StageLayout
from ..stage_manifest import StageManifestError, find_stage_dir, resolve_stage_key
from ..task_fingerprint import TaskFingerprintError, require_checkpoint_task

_LABELS = {
    "randomize_friction": "Sliding friction",
    "randomize_body_mass_scale": "Body mass",
    "randomize_actuator_kp_scale": "Actuator gain",
    "randomize_actuator_force_limit_scale": "Actuator force limit",
    "randomize_total_mass_scale": "Total mass (training only)",
    "randomize_payload_kg": "Payload (training only)",
    "actuation_delay_range_s": "Training delay",
    "actuation_delay_eval_s": "Evaluation delay",
    "observation_noise_std": "Observation noise SD",
    "observation_noise_eval": "Evaluation noise",
}
DRAW_KEYS = {key.removeprefix("randomize_"): key for key in EPISODE_PHYSICS_ENV_KEYS}
DRAW_KEYS["actuation_delay_s"] = "actuation_delay_range_s"
_VECTORS = {"body_mass_scale", "actuator_kp_scale", "actuator_force_limit_scale"}


def _unit(key: str) -> str:
    if key.endswith("_scale"):
        return "×"
    if key.endswith("_kg"):
        return "kg"
    return "s" if key.endswith("_s") else ""


def parameter_label(key: str) -> str:
    """Label an environment setting or a measured quantity (including its units)."""
    label = _LABELS.get(DRAW_KEYS.get(key, key), key)
    return f"{label} ({_unit(key)})" if key in DRAW_KEYS and _unit(key) else label


def setting_text(key: str, value: Any) -> str:
    """Print one recorded setting. Identical bounds describe a fixed level."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, Mapping):
        return ", ".join(f"{name}={std:g}" for name, std in sorted(value.items()))
    unit = _unit(key)
    suffix = f" {unit}" if unit else ""
    if isinstance(value, (list, tuple)):
        low, high = value
        return f"{low:g}–{high:g}{suffix}" if low != high else f"{low:g}{suffix} (fixed)"
    return f"{value:g}{suffix}"


def recorded_randomization(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Recover settings from the stage record. Missing legacy keys alone never prove 'off'."""
    record = record or {}
    unknown: dict[str, Any] = {"status": "unknown", "source": "unavailable", "configured": {}, "warnings": []}
    candidates = {}
    marker = record.get("domain_randomization")
    if marker is not None:
        if (
            not isinstance(marker, Mapping)
            or not isinstance(marker.get("configured"), dict)
            or marker != training_randomization(marker["configured"])
        ):
            return {**unknown, "warnings": ["Invalid training randomization record."]}
        candidates["domain_randomization"] = marker
    env_key = "reward_weights" if "reward_weights" in record else "env_kwargs"
    weights = record.get(env_key)
    if isinstance(weights, Mapping):
        settings = training_randomization(weights)
        if settings["status"] != "disabled" or marker is not None:
            candidates[env_key] = settings
    task = record.get("task_fingerprint")
    if isinstance(task, Mapping) and isinstance(task.get("env"), Mapping):
        try:
            require_checkpoint_task(task, artifact="recorded task")
        except TaskFingerprintError:
            unknown["warnings"].append("Could not verify the recorded task fingerprint.")
        else:
            if any(record.get(key, task.get(key)) != task.get(key) for key in ("species", "embodiment", "stage")):
                return {**unknown, "warnings": ["The recorded task belongs to a different model or stage."]}
            candidates["task_fingerprint.env"] = training_randomization(task["env"])
    if not candidates:
        return unknown
    source, first = next(iter(candidates.items()))
    if first["status"] == "unknown" or any(item != first for item in candidates.values()):
        return {**unknown, "warnings": ["Invalid or inconsistent training randomization settings."]}
    return {**unknown, "source": source, "status": first["status"], "configured": first["configured"]}


def _record(stage: Path, record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    result = dict(record if record is not None else read_recorded_stage_config(stage) or {})
    if "task_fingerprint" not in result and "domain_randomization" not in result:
        task = read_json_object(StageLayout(stage).file("task_fingerprint.json"))
        if task:
            result["task_fingerprint"] = task
    return result


def _compare(stage: Path, record: dict[str, Any], report: dict[str, Any]) -> None:
    """Use the declared parent (including a copied ancestor), never directory sort order."""
    if "stage" not in record or "species" not in record or "embodiment" not in record:
        return
    try:
        model = ModelId.from_record(record)
        parent = resolve_stage_key(model, record["stage"]).warm_start_from
        if not parent:
            return
        report["previous_stage"] = parent
        root = RunLayout.for_stage(stage).run_dir
        run = record.get("run")
        run = run if isinstance(run, Mapping) else {}
        if run.get("parent_run_id"):
            from ..result_bundle import ANCESTORS_DIRNAME

            directory = root / ANCESTORS_DIRNAME / parent
        else:
            directory = find_stage_dir(root, resolve_stage_key(model, parent).reference)
        if directory.is_symlink() or directory.parent.is_symlink() or not directory.is_dir():
            return
        prior = _record(directory)
        if not model.matches(prior) or resolve_stage_key(model, prior.get("stage", "")).id != parent:
            return
        expected = run.get("parent_task_sha256")
        if expected is not None:
            task = require_checkpoint_task(prior.get("task_fingerprint"), artifact="parent task")
            if task["task_sha256"] != expected:
                report["warnings"].append("The recorded parent task differs from the available stage.")
                return
        previous = recorded_randomization(prior)
        if "unknown" in (previous["status"], report["status"]):
            return
        before, after = previous["configured"], report["configured"]
        report["changes"] = {
            key: {"before": before.get(key), "after": after.get(key)}
            for key in sorted(before.keys() | after.keys())
            if before.get(key) != after.get(key)
        }
    except (OSError, ValueError, TypeError, StageManifestError, TaskFingerprintError):
        report["warnings"].append("Could not verify the parent stage for comparison.")


@dataclass
class _Moments:
    """Streaming population statistics, pooling draws within a body or actuator family."""

    bounds: list[float] | None
    bins: list[int] = field(default_factory=lambda: [0] * 10)
    count: int = 0
    episodes: int = 0
    mean: float = 0.0
    m2: float = 0.0
    low: float = math.inf
    high: float = -math.inf

    def add(self, values: list[float]) -> None:
        self.episodes += 1
        for x in values:
            self.count += 1
            delta = x - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (x - self.mean)
            self.low, self.high = min(self.low, x), max(self.high, x)
            if self.bounds and self.bounds[0] < self.bounds[1]:
                low, high = self.bounds
                if low <= x <= high:
                    # Include the upper endpoint, in particular for quantized delays.
                    index = int((x - low) / (high - low) * len(self.bins))
                    self.bins[min(index, len(self.bins) - 1)] += 1

    def result(self) -> dict[str, Any]:
        result: dict[str, Any] = dict(
            count=self.count,
            episodes=self.episodes,
            min=self.low,
            mean=self.mean,
            max=self.high,
            std=math.sqrt(self.m2 / self.count),
        )
        if self.bounds and self.bounds[0] < self.bounds[1]:
            result["histogram"] = dict(low=self.bounds[0], high=self.bounds[1], counts=self.bins)
        return result


def _draws(cell: str) -> dict[str, list[float]]:
    """Validate the complete CSV cell before counting any part of the episode."""
    data = json.loads(cell)
    if not isinstance(data, dict) or not data or data.keys() - DRAW_KEYS.keys():
        raise ValueError("Invalid episode parameters")
    result = {}
    for name, value in data.items():
        values = value if name in _VECTORS else [value]
        if not isinstance(values, list) or not values or not all(map(nonnegative, values)):
            raise ValueError("Invalid episode measurement")
        if name not in ("actuation_delay_s", "payload_kg") and min(values) <= 0:
            raise ValueError("Expected positive values")
        result[name] = values
    return result


def _summarize(rows: Iterable[Mapping[str, Any]], report: dict[str, Any]) -> None:
    stats: dict[str, _Moments] = {}
    invalid = sampled = episodes = 0
    for row in rows:
        episodes += 1
        cell = row.get(DRAW_COLUMN)
        if not cell:
            continue
        try:
            draws = _draws(cell)
        except (ValueError, TypeError, OverflowError, RecursionError):
            invalid += 1
            continue
        for name, values in draws.items():
            if name not in stats:
                stats[name] = _Moments(report["configured"].get(DRAW_KEYS[name]))
            stats[name].add(values)
        sampled += 1
    warnings = report["warnings"]
    observed = {}
    for name, metric in stats.items():
        if math.isfinite(metric.m2):
            observed[name] = metric.result()
        else:
            warnings.append(f"Cannot summarize extreme values of {name}.")
    report.update(episodes=episodes, sampled_episodes=sampled, observed=observed)
    if invalid:
        warnings.append(f"Skipped {invalid} malformed episode record(s).")
    if report["status"] == "disabled" and sampled:
        report.update(status="unknown", source="conflicting records")
        warnings.append("Draws were recorded despite disabled settings.")
    elif report["status"] == "enabled":
        for name, key in DRAW_KEYS.items():
            bounds = report["configured"].get(key)
            series = stats.get(name)
            if series and (not bounds or series.low < bounds[0] - 1e-9 or series.high > bounds[1] + 1e-9):
                warnings.append(f"Observed {name} outside the recorded settings.")
            if sampled and bounds and (series is None or series.episodes != sampled):
                warnings.append(f"Incomplete episode measurements for {name}.")


def stage_randomization(
    stage: Path, *, record: Mapping[str, Any] | None = None, rows: Iterable[Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Combine stage settings, measured training draws and parent changes without rewriting the archive."""
    record = _record(stage, record)
    report = recorded_randomization(record)
    if not record:
        # A copied progress log may be the only surviving training record.
        progress = read_json_object(StageLayout(stage).file("progress.json"))
        if progress and "domain_randomization" in progress:
            report = recorded_randomization({"domain_randomization": progress["domain_randomization"]})
            report["source"] = "progress.json"
    report.update(episodes=0, sampled_episodes=0, observed={}, previous_stage=None, changes=None)
    if rows is not None:
        _summarize(rows, report)
    else:
        try:
            with StageLayout(stage).file(TRAIN_EPISODES_FILENAME).open(encoding="utf-8", newline="") as stream:
                _summarize(csv.DictReader(stream), report)
        except FileNotFoundError:
            pass
        except (OSError, UnicodeError, csv.Error):
            report["warnings"].append("The training ledger could not be read.")
    _compare(stage, record, report)
    return report


def randomization_columns(report: Mapping[str, Any]) -> dict[str, str | int]:
    """Keep the cross-run table flat and its structured values lossless."""
    columns = {}
    for key, value in report.items():
        if value is None:
            value = ""
        elif not isinstance(value, (str, int)):
            value = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
        columns[f"domain_randomization_{key}"] = value
    return columns
