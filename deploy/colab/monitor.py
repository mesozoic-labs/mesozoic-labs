"""Advisory progress and checkpoint observations. Never infer release or authorize recovery."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from environments.shared import swimmer_config
from environments.shared.run_tree import RUN_TREES
from environments.shared.species_names import require_model_id
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname, stage_label
from notebook_support.sb3 import marine_training

_DRIVE = Path("/content/drive/MyDrive")
_LOGS = _DRIVE / "mesozoic-labs/logs"


def _local(drive, path):
    root = drive.resolve()
    file = root / path.relative_to(_DRIVE)
    if file.resolve() != file:
        raise ValueError("Unexpected Drive symlink")
    return file


def _timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Missing timezone")
    return stamp.astimezone(timezone.utc)


def _match(row, **expected):
    if not isinstance(row, dict) or any(
        type(row.get(key)) is not type(value) or row[key] != value for key, value in expected.items()
    ):
        raise ValueError("Inconsistent training identity")


def _sample(receipt, read):
    """Return counter, report time, reported periodic step and expected files."""
    path = Path(receipt["path"])
    species, seed, stage = receipt["species"], receipt["seed"], receipt["stage"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", receipt["run_id"]) or type(seed) is not int:
        raise ValueError("Missing run identity")
    if species in swimmer_config.SPECIES:
        if (
            stage not in swimmer_config.BEHAVIORS
            or receipt.get("behavior", stage) != stage
            or receipt.get("embodiment", "anatomical") != "anatomical"
        ):
            raise ValueError("Unexpected swimmer identity")
        model = require_model_id(species, "anatomical")
        if path == model.path(_LOGS) / "ppo" / receipt["run_id"]:
            from notebook_support.sb3.marine_curriculum import stage_dir

            path = stage_dir(path, stage)
        elif path.parent not in (
            _LOGS / marine_training.run_tree(species, stage),
            _LOGS / "marine" / species / stage,
        ) or not re.fullmatch(r"\d{8}_\d{6}_\d{6}", path.name):
            raise ValueError("Unexpected swimmer directory")
        settings = read(path / "settings.json")
        if settings is None:
            raise FileNotFoundError
        _match(settings, species=species, seed=seed, behavior=stage)
        if settings.get("embodiment", "anatomical") != "anatomical":
            raise ValueError("Unexpected swimmer embodiment")
        row = read(path / "progress.json")
        if row is None:
            raise FileNotFoundError
        if any(
            row.get(k, value) != value
            for k, value in (("species", species), ("embodiment", "anatomical"), ("behavior", stage))
        ):
            raise ValueError("Inconsistent swimmer progress identity")
        if row["state"] in ("trained", "screening", "complete"):
            return None  # Screening and publication can take longer than the warning interval.
        if row["state"] not in ("training", "checkpoint"):
            raise ValueError("Unknown progress state")
        steps = row["total_decisions"]
        checkpoint, files = None, []
        if name := row.get("latest_checkpoint"):
            match = re.fullmatch(rf"checkpoints/{stage}-([1-9]\d*)\.zip", name)
            if not match:
                raise ValueError("Unexpected swimmer checkpoint")
            checkpoint = int(match[1])
            files = [path / name]
        return steps, None, checkpoint, files, settings.get("checkpoint_every")

    model = require_model_id(species, receipt.get("embodiment", "anatomical"))
    if path.parent.name not in RUN_TREES or path != model.path(_LOGS) / path.parent.name / receipt["run_id"]:
        raise ValueError("Unexpected land directory")
    stage = re.sub(r"^\d{2}_", "", stage)
    folder = stage_dirname(model, stage)
    if receipt["stage"] not in (stage, folder):
        raise ValueError("Incorrect stage position")
    directory = path / "stages" / folder
    row = read(directory / "training/progress.json")
    if row is None:
        raise FileNotFoundError
    _match(row, species=species, seed=seed, stage=stage, run_id=receipt["run_id"], embodiment=model.embodiment)
    if row["status"] == "ended":
        return None
    if row["status"] != "training":
        raise ValueError("Unknown progress state")
    checkpoint = row["checkpoints"]["latest_periodic_timesteps"]
    files = []
    if checkpoint is not None:
        prefix = stage_label(load_stage_manifest(model).by_id(stage).reference)
        files = [
            directory / "checkpoints" / f"{prefix}{mid}_{checkpoint}_steps.{ext}"
            for mid, ext in (("", "zip"), ("_vecnormalize", "pkl"))
        ]
    return row["timesteps"], _timestamp(row["written_at"]), checkpoint, files, receipt.get("checkpoint_every")


def training_health(
    receipt: dict,
    *,
    read_json=None,
    drive: Path | None = None,
    previous: dict | None = None,
    stale_after: int = 1800,
    now: datetime | None = None,
) -> dict:
    """Compare a live training receipt with its trainer report and an optional previous observation.

    The two UTC fields are observation times of the last advances, not file creation
    times. Persist the result outside Drive and supply it on subsequent polls. Only
    a synced Drive can confirm file presence here. Recovery verifies the contents.
    """
    if receipt.get("event") != "training" or receipt.get("state") not in ("training", "checkpoint"):
        return {}
    if stale_after <= 0:
        raise ValueError("A positive stale interval is required")
    now = now or datetime.now(timezone.utc)

    def read(path):
        row = read_json(str(path)) if read_json else None
        if row is None and drive is not None:
            row = json.loads(_local(drive, path).read_text())
        return row

    try:
        identity = {key: receipt[key] for key in ("run_id", "seed", "species", "attempt", "stage")}
        if type(identity["attempt"]) is not int or identity["attempt"] < 1:
            raise ValueError("Invalid attempt")
        last = previous if isinstance(previous, dict) and all(previous.get(k) == v for k, v in identity.items()) else {}
        try:
            sample = _sample(receipt, read)
        except OSError:
            sample = (0, None, None, [], None)
            missing = True
        else:
            missing = False
        if sample is None:
            return {}
        steps, stamp, checkpoint, files, interval = sample
        reported = receipt.get("steps", 0)
        if type(steps) is not int or steps < 0 or type(reported) is not int or reported < 0:
            raise ValueError("Invalid counter")
        if checkpoint is not None and (type(checkpoint) is not int or not 0 < checkpoint <= steps):
            raise ValueError("Invalid checkpoint step")
        checkpoint_stamp = stamp
        if reported >= steps and receipt.get("utc"):
            observed = _timestamp(receipt["utc"])
            stamp = max(stamp, observed) if stamp else observed
        steps = max(steps, reported)
        # Swimmer reports have no timestamp. Observe advances between polls.
        stamp = stamp or (now if not missing else None)
        issues = []
        result = dict(identity, steps=steps, checkpoint_step=checkpoint, checkpoint_files="unchecked", issues=issues)
        for field, counter, value, when in (
            ("progress", "steps", steps, stamp),
            ("checkpoint", "checkpoint_step", checkpoint, checkpoint_stamp or stamp),
        ):
            key = f"{field}_utc"
            if last.get(key) and (value or 0) <= (last.get(counter) or 0):
                when = _timestamp(last[key])
            if when and when > now:
                when = now
            result[key] = when.isoformat() if when else None
            if field == "checkpoint" and missing:
                state = "unavailable"
            elif field == "checkpoint" and checkpoint is None and interval == 0:
                state = "disabled"
            elif field == "checkpoint" and interval and steps < (checkpoint or 0) + int(interval):
                state = "pending" if checkpoint is None else "fresh"
            elif not when:
                state = "unknown"
            elif (now - when).total_seconds() >= stale_after:
                state = "stale"
            elif value is None:
                state = "pending"
            else:
                state = "fresh"
            result[field] = state
            if state in ("unknown", "unavailable", "stale"):
                issues.append(f"{field}_{state}")
        if drive is not None and files:
            try:
                present = all(file.is_file() and file.stat().st_size > 0 for file in (_local(drive, p) for p in files))
            except OSError:
                present = False
            result["checkpoint_files"] = "present" if present else "incomplete"
            if not present:
                result["checkpoint"] = "incomplete"
                issues.append("checkpoint_incomplete")
        return result
    except (ValueError, TypeError, KeyError, RuntimeError, OverflowError):
        return {"progress": "unknown", "checkpoint": "unavailable", "issues": ["check_training_evidence"]}
