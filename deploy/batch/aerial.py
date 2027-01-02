"""Plan and run one experimental PPO glide in a pinned Batch image."""

import argparse
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.file_io import atomic_write_json, read_json_object, sha256_hex
from environments.shared.motion.aerial_config import BEHAVIORS, ROLLOUT, SPECIES
from environments.shared.paths import REPOSITORY_ROOT, training_logs_root
from environments.shared.run_tree import ppo_screen_tree
from environments.shared.species_names import require_model_id

from .outcome import Outcome
from .recipe import validate_bucket
from .timing import resources

QUICK_STEPS = ROLLOUT
FULL_STEPS = 32_000
SUMMARY = "reports/summary.json"
FILES = ("run.json", "policy.zip", "observation.pkl", "evaluation.json", "batch.json")


def _validate(species, seed, run_id, behavior, steps, parent, image):
    if species not in SPECIES or behavior not in BEHAVIORS:
        raise ValueError("Unknown aerial species or behavior")
    if type(seed) is not int or not 0 <= seed < 2**32 - 1000:
        raise ValueError("Invalid Batch seed")
    if type(steps) is not int or steps <= 0 or steps % ROLLOUT:
        raise ValueError(f"Use a positive multiple of {ROLLOUT} decisions")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("Pin a training image")
    if parent and (behavior == BEHAVIORS[0] or parent == run_id):
        raise ValueError("Choose a different run from the previous behavior. Hold has no parent.")
    if parent and re.fullmatch(r"meso-[0-9a-f]{20}-[0-9]+", parent):
        raise ValueError("Use the aerial run ID, without the Batch job attempt suffix")
    for value in (run_id, parent) if parent else (run_id,):
        if not re.fullmatch(r"meso-[a-z0-9-]{1,58}", value):
            raise ValueError("Expected a bare Batch run ID")


def job(deploy, species, seed, run_id, *, behavior, steps, parent=None, timeout_hours=None):
    """Build a single GCS job, without importing MuJoCo or creating a cloud client."""
    from .launch import task_spec

    _validate(species, seed, run_id, behavior, steps, parent, deploy.digest)
    if not deploy.bucket:
        raise ValueError("Aerial Batch runs require Cloud Storage")
    command = [
        "-m",
        "deploy.batch.aerial",
        "--species",
        species,
        "--seed",
        str(seed),
        "--run-id",
        run_id,
        "--image",
        deploy.digest,
        "--behavior",
        behavior,
        "--steps",
        str(steps),
    ]
    if parent:
        command.extend(["--parent", parent])
    limits = resources("aerial", False, steps, 1 if timeout_hours is None else timeout_hours)
    return task_spec(deploy, command, species, behavior, "aerial", run_id, [seed], limits)


def _inventory(root):
    return [
        {"path": name, "size_bytes": (root / name).stat().st_size, "sha256": sha256_hex(root / name)} for name in FILES
    ]


def _parent(bucket, task, parent, temp):
    """Read a published, adjacent run from the worker's trusted create-only bucket."""
    from .gcs import ROOT

    tree = ppo_screen_tree(require_model_id(task.species, "anatomical")).as_posix()
    prefix = f"{ROOT}/logs/{tree}/{parent}/"
    entries = {item["name"].removeprefix(prefix): item for item in bucket.list(prefix)}
    if set(entries) != {*FILES, SUMMARY}:
        raise ValueError("Missing or incomplete aerial parent")
    # Pilot runs contain one small MLP, its statistics and four short JSON records.
    for name in (SUMMARY, *FILES):
        if not 0 < int(entries[name]["size"]) <= 16 * 1024**2:
            raise ValueError("Unexpected aerial artifact size")
        path = temp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        bucket.download(entries[name], path)
    summary = read_json_object(temp / SUMMARY) or {}
    if (
        summary.get("species") != task.species
        or summary.get("behavior") != task.parent
        or summary.get("run_id") != parent
        or summary.get("files") != _inventory(temp)
    ):
        raise ValueError("The published aerial parent does not match its identity or files")
    return temp


def run(bucket, *, species, seed, run_id, behavior, steps, image, parent=None):
    from environments.shared.motion.aerial import Task
    from environments.shared.motion.train_aerial import train, verify_run

    from .gcs import GCSStorage

    _validate(species, seed, run_id, behavior, steps, parent, image)
    task = Task(species, behavior)
    outcome = Outcome(seed)
    identity = dict(species=species, behavior=behavior, run_id=run_id)
    try:
        tree = ppo_screen_tree(require_model_id(species, "anatomical")).as_posix()
        directory = training_logs_root() / tree / run_id
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip()
        record = dict(
            **identity, tree=tree, image=image, repository_commit=commit, seed=seed, budget=steps, parent=parent
        )
        storage = GCSStorage(bucket, directory, record, final_only=True, marker=SUMMARY)
        storage.open(resume=False)
        with TemporaryDirectory() as tmp:
            source = _parent(bucket, task, parent, Path(tmp)) if parent else None
            report = train(task, directory, steps, seed, warm_start=source)
        verify_run(directory, report, training=True)
        atomic_write_json(directory / "batch.json", record)
        summary = dict(
            **record,
            files=_inventory(directory),
            policy=report["policy"]["summary"],
            scripted=report["scripted"]["summary"],
        )
        atomic_write_json(directory / SUMMARY, summary, allow_nan=False)
        storage.publish()
        outcome.published("screen")
    except BaseException:
        outcome.log("failed", **identity)
        raise
    outcome.log("completed", **identity)


def main():
    from .bucket import Bucket

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--species", required=True, choices=SPECIES)
    parser.add_argument("--behavior", required=True, choices=BEHAVIORS)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--parent")
    args = parser.parse_args()
    _validate(**vars(args))
    bucket = os.environ["GCS_BUCKET"]
    validate_bucket(bucket)
    run(Bucket.connect(bucket), **vars(args))


if __name__ == "__main__":
    main()
