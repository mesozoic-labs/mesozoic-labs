"""Read native swimming gate evidence from a managed run or a reviewed result.

The catalog retains the two JSON files only. Training additionally requires
the original policy archive and verifies it at every link of the chain.
"""

import re
from pathlib import Path

from environments.shared.file_io import read_json_object, sha256_hex
from environments.shared.model_id import ModelId
from environments.shared.motion import swim_gate
from environments.shared.run_tree import CERTIFY

SCHEMA = "mesozoic.swim-certification/v1"


def run_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value) or value == "auto":
        raise ValueError("Use a plain run ID for RUN_ID or TRUNK_FROM.")
    return value


def lineage(record: dict) -> dict:
    return {key: record[key] for key in ("run_id", "behavior", "checkpoint_sha256")}


def artifact(path: Path) -> Path:
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or linked certification artifact: {path}")
    return path


def read_evidence(run: Path, model: ModelId, behavior: str) -> dict:
    """Verify the commit marker, identity and held-out evidence without a simulator."""
    marker = read_json_object(artifact(run / "run.json")) or {}
    path = artifact(run / "certification.json")
    data = read_json_object(path) or {}
    identity = {
        **model.record(),
        "algorithm": "PPO",
        "run_kind": CERTIFY,
        "run_id": run_id(run.name),
        "behavior": behavior,
        "schema": SCHEMA,
    }
    if (
        any(marker.get(k) != v or data.get(k) != v for k, v in identity.items())
        or marker.get("certificate_sha256") != sha256_hex(path)
        or marker.get("screen_only", False) is not False
        or data.get("screen_only", False) is not False
        or type(data.get("seed")) is not int
        or data["seed"] < 0
        or marker.get("seed") != data["seed"]
        or type(data.get("steps")) is not int
        or data["steps"] <= 0
        or marker.get("steps") != data["steps"]
        or type(data.get("passed")) is not bool
        or not isinstance(data.get("plant_sha256"), str)
    ):
        raise ValueError(f"Inconsistent swimming run identity or certificate in {run}")
    recipe = data.get("recipe")
    if (
        not isinstance(recipe, dict)
        or type(recipe.get("timesteps")) is not int
        or recipe["timesteps"] <= 0
        or type(recipe.get("checkpoint_every")) is not int
        or recipe["checkpoint_every"] < 0
        or type(recipe.get("mechanical_work_weight")) not in (int, float)
        or "parent" not in data
    ):
        raise ValueError("Missing swimming recipe or lineage")
    seeds = data.get("selection_seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or (
            len(set(seeds)) != len(seeds)
            or data["seed"] in seeds
            or set(swim_gate.SEEDS).intersection([data["seed"], *seeds])
        )
    ):
        raise ValueError("Invalid training or selection seeds")
    passing = data.get("passing_seeds")
    required = data.get("certification_seeds")
    if (
        type(required) is not int
        or required < 1
        or not isinstance(passing, list)
        or any(type(seed) is not int or seed < 0 for seed in passing)
        or passing != sorted(set(passing))
        or (data["passed"] and data["seed"] not in passing)
        or set(passing).intersection((*seeds, *swim_gate.SEEDS))
    ):
        raise ValueError("Invalid swimming replication record")
    outcome = status(data["passed"], len(passing), required)
    if data.get("certification_status", outcome) != outcome or data.get("replicated") is not (outcome == "replicated"):
        raise ValueError("Inconsistent swimming replication status")
    data["certification_status"] = outcome
    if data["passed"]:
        gate = data.get("gate")
        if (
            not isinstance(gate, dict)
            or not swim_gate.passes(gate, behavior)
            or not model.matches(gate)
            or data.get("plant_sha256") != gate["plant_sha256"]
            or data.get("checkpoint_sha256") != gate["checkpoint_sha256"]
        ):
            raise ValueError(f"Invalid paired gate or selected checkpoint in {run}")
    return data


def same_recipe(first: dict, second: dict) -> bool:
    """Group only comparable passing runs, never trusting a stored replication count."""
    return all(
        first[key] == second[key]
        for key in ("species", "embodiment", "behavior", "plant_sha256", "parent", "recipe", "selection_seeds")
    )


def status(passed: bool, count: int, required: int) -> str:
    """A passing seed can start the next task while replication is pending."""
    if not passed:
        return "failed"
    if count < required:
        return "provisional"
    return "replicated" if count > 1 else "certified"
