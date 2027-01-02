"""Independent, policy-only certification on fixed, paired open-water starts.

The lightweight protocol and verdict reader are also used by catalog and results
tools. Only running the gate needs the simulator and the restricted PPO loader.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

from environments.shared.hold_timing import SWIM_TIMESTEPS_MS
from environments.shared.run_tree import CERTIFY
from environments.shared.swimmer_config import BEHAVIORS, SPECIES

from .swim_screen import DECISION_S, FOLLOW_COMMAND_SCHEMA, finite, horizon_s, paired_counts

if TYPE_CHECKING:
    from .train_marine import Task

GATE_KIND = "swim_paired_v1"
# Four harder fin starts and four ordinary ones. Both push signs, six cruises
# and two hovers, and two of each left/right × climb/dive combination.
SEEDS = (8810, 8811, 8812, 8817, 9811, 9812, 9815, 9816)
_CLOCKS = tuple(f"{ms}ms" for ms in SWIM_TIMESTEPS_MS)
_REQUIRED = f"All {len(SEEDS)} held-out starts must pass at both 2 ms and 1 ms without physics faults."
CRITERIA = {
    "hold": f"Maintain depth, tilt and drift limits for 10 s. {_REQUIRED}",
    "recover": f"After a vertical push at 2–3 s, regain station by 10 s and hold through 40 s. {_REQUIRED}",
    "locomote": f"Hold station or track a level cruise in either turn direction from 10 s through 40 s. {_REQUIRED}",
    "follow_direction": f"Track left and right climbs and dives from 10 s through 40 s. {_REQUIRED}",
}


def _complete_trial(trial: dict | None, seed: int, behavior: str) -> bool:
    return (
        isinstance(trial, dict)
        and type(trial.get("seed")) is int
        and trial["seed"] == seed
        and type(trial.get("decisions")) is int
        and trial["decisions"] == round(horizon_s(behavior) / DECISION_S)
        and trial.get("is_success") is True
        and trial.get("within_limits") is True
        and trial.get("physics_failure") is False
        and trial.get("terminated") is False
        and trial.get("truncated") is True
        and trial.get("first_failure", False) is None
        and trial.get("first_failure_s", False) is None
        and trial.get("command_schema") == (FOLLOW_COMMAND_SCHEMA if behavior == "follow_direction" else None)
    )


def _commands_match(pairs: list[dict], behavior: str) -> bool:
    """A paired command must be identical at both clocks and cover the task's directions."""
    if behavior in ("hold", "recover"):
        # The original fin Hold has no command fields at all.
        return all(
            pair[clock].get(key, 0) == 0
            for pair in pairs
            for clock in _CLOCKS
            for key in ("target_speed_m_s", "target_heading_deg", "target_elevation_deg")
        )
    follow = behavior == "follow_direction"
    fields = ["target_speed_m_s", "target_heading_deg"]
    if follow:
        fields.append("target_elevation_deg")
    directions: Counter = Counter()
    for pair in pairs:
        operating, reference = (pair[clock] for clock in _CLOCKS)
        if any(
            not finite(operating.get(key)) or not finite(reference.get(key)) or operating[key] != reference[key]
            for key in fields
        ):
            return False
        speed, turn = operating["target_speed_m_s"], operating["target_heading_deg"]
        if not follow and speed == turn == 0:
            continue  # Hover has no direction.
        if speed <= 0 or turn == 0 or (follow and operating["target_elevation_deg"] == 0):
            return False
        directions[turn > 0, follow and operating["target_elevation_deg"] > 0] += 1
    # Six level cruises and two hovers, or two climbs and dives in each turn direction.
    return sorted(directions.values()) == ([2, 2, 2, 2] if follow else [3, 3])


def _all_pass(pairs: list[dict] | None, behavior: str) -> bool:
    """Require exactly one complete pair for each prescribed start in panel order."""
    return (
        isinstance(pairs, list)
        and len(pairs) == len(SEEDS)
        and all(
            isinstance(pair, dict)
            and pair.get("kind") == "policy"
            and type(pair.get("seed")) is int
            and pair["seed"] == seed
            and pair.get("passed_both") is True
            and all(_complete_trial(pair.get(clock), seed, behavior) for clock in _CLOCKS)
            for pair, seed in zip(pairs, SEEDS, strict=True)
        )
        and _commands_match(pairs, behavior)
    )


def passes(record: dict, behavior: str) -> bool:
    """Recheck the stored outcomes, independently of the verdict and marginal counts."""
    if (
        not isinstance(record, dict)
        or record.get("gate_kind") != GATE_KIND
        or record.get("screen_only", False) is not False
        or record.get("run_kind", CERTIFY) != CERTIFY
        or record.get("species") not in SPECIES
        or record.get("embodiment") != "anatomical"
        or behavior not in BEHAVIORS
        or record.get("behavior") != behavior
        or record.get("command_schema") != (FOLLOW_COMMAND_SCHEMA if behavior == "follow_direction" else None)
        or record.get("seeds") != list(SEEDS)
        or any(type(seed) is not int for seed in record["seeds"])
        or record.get("passed") is not True
        or not _all_pass(record.get("pairs"), behavior)
    ):
        return False
    for field in ("checkpoint_sha256", "plant_sha256"):
        digest = record.get(field)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            return False
    counts = {**paired_counts(record["pairs"]), "physics_failures": 0}
    return all(type(record.get(key)) is int and record[key] == value for key, value in counts.items())


def _evaluate_starts(seeds: tuple[int, ...], *, task: Task, archive: bytes, output: Path) -> list[dict]:
    from environments.shared.sb3_runtime import configure_tensorboard

    from .train_marine import _load_policy, evaluate_pair

    configure_tensorboard()
    import torch

    torch.set_num_threads(1)
    # Evaluation never permits a source-task or plant override.
    model = _load_policy(archive, task)
    if getattr(model, "marine_decision_s", None) != DECISION_S:
        raise ValueError("Certification requires the current marine decision interval.")
    if model.seed in SEEDS:
        raise ValueError("The checkpoint's training seed overlaps the held-out swimming starts.")

    def predict(obs):
        return model.predict(obs, deterministic=True)[0]

    return [evaluate_pair("policy", predict, seed, output, env_factory=task.factory) for seed in seeds]


def evaluate(task: Task, checkpoint: Path, output: Path, *, workers: int) -> dict:
    """Write fresh paired traces and return the evidence for the caller to publish."""
    from .marine_plant import current_plant

    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive number of swimming gate workers")
    archive = checkpoint.read_bytes()
    run = partial(_evaluate_starts, task=task, archive=archive, output=output)
    count = min(workers, len(SEEDS))
    if count == 1:
        pairs = run(SEEDS)
    else:
        # Load once per worker. Keep the same evidence order as serial evaluation.
        groups = [SEEDS[i * len(SEEDS) // count : (i + 1) * len(SEEDS) // count] for i in range(count)]
        with ProcessPoolExecutor(count, mp_context=get_context("spawn")) as pool:
            pairs = [pair for group in pool.map(run, groups) for pair in group]
    return {
        "gate_kind": GATE_KIND,
        **task.model_id.record(),
        "behavior": task.behavior,
        **task.command_metadata,
        "checkpoint_sha256": hashlib.sha256(archive).hexdigest(),
        "plant_sha256": current_plant(task.species)["sha256"],
        "seeds": list(SEEDS),
        "pairs": pairs,
        **paired_counts(pairs),
        "physics_failures": sum(pair[clock]["physics_failure"] for pair in pairs for clock in _CLOCKS),
        "passed": _all_pass(pairs, task.behavior),
    }
