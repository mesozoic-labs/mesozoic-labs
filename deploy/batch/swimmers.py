"""Bridge native swimmer checkpoints and reports to Batch storage."""

import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.file_io import atomic_write_json, atomic_write_text, read_json_object, sha256_hex
from environments.shared.hold_timing import SWIM_TIMESTEPS_MS
from environments.shared.model_id import ModelId
from notebook_support.sb3 import saved_reports

from . import gcs
from .authorize import FOLDER
from .bucket import Bucket
from .drive import is_owned
from .recipe import MAX_ARCHIVE_BYTES, checkpoint_source

SUMMARY = "reports/summary.json"


def _download(client, targets, source, folder):
    """Read only the explicitly named, published policy from this animal's tree."""
    tree, run, name = source
    path = folder / Path(name).name
    if isinstance(client, Bucket):
        prefix = f"{gcs.ROOT}/logs/{tree}/{run}/"
        for key in (SUMMARY, name):
            matches = [x for x in client.list(prefix + key) if x["name"] == prefix + key]
            if len(matches) != 1:
                raise ValueError("Missing published swimmer checkpoint or summary")
        entry = matches[0]
    else:
        parent = targets[tree]
        parts = (run, *Path(name).parts)
        for index, part in enumerate(parts):
            matches = [x for x in client.list(parent) if x["name"] == part]
            if len(matches) != 1 or not is_owned(matches[0]):
                raise ValueError("Missing, duplicate or foreign swimmer checkpoint")
            entry = matches[0]
            if (index < len(parts) - 1) != (entry["mimeType"] == FOLDER):
                raise ValueError("Invalid checkpoint path")
            parent = entry["id"]
    if not 0 < int(entry["size"]) <= MAX_ARCHIVE_BYTES:
        raise ValueError("Invalid policy archive size")
    if isinstance(client, Bucket):
        client.download(entry, path)
    else:
        client.download(entry["id"], path)
        if sha256_hex(path) != entry.get("sha256Checksum"):
            raise ValueError("Corrupt swimmer checkpoint")
    return path


def _screen(policy, step):
    screen = read_json_object(policy.with_suffix("") / "screen.json")
    if not screen or screen.get("total_decisions") != step or screen.get("checkpoint_sha256") != sha256_hex(policy):
        raise ValueError("Missing or mismatched swimmer checkpoint screen")
    trials = policy.with_suffix("") / "evaluation"
    if not screen.get("seeds") or any(
        not (trials / f"{phase}-{seed}-{ms}ms.json").is_file()
        for phase in ("policy", "zero")
        for seed in screen["seeds"]
        for ms in SWIM_TIMESTEPS_MS
    ):
        raise ValueError("Missing swimmer evaluation evidence")
    return screen


def periodic(storage, stage, row, saved):
    """A checkpoint becomes recoverable only after its atomic screen and raw trials exist."""
    latest = row.get("latest_checkpoint")
    print(f"Swimmer {stage} {row['state']} · {row['steps']:,} / {row['target']:,} decisions", flush=True)
    if not latest or getattr(storage, "final_only", False):
        return saved
    run = storage.run
    budget = storage.identity["budget"]
    initial = row["target"] - budget  # exclude any external warm start
    if latest != f"{stage}.zip":
        match = re.fullmatch(rf"checkpoints/{stage}-([0-9]+)\.zip", latest)
        if not match or not 0 < int(match[1]) - initial < budget:
            raise ValueError("Unexpected swimmer checkpoint")
        if int(match[1]) - initial <= saved:
            return saved
    # Polling can skip a save or see a checkpoint before the evaluator has finished.
    candidates = sorted(
        (int(path.stem.removeprefix(f"{stage}-")), path) for path in (run / "checkpoints").glob(f"{stage}-*.zip")
    )
    for step, path in candidates:
        consumed = step - initial
        if consumed <= saved or step > row["steps"]:
            continue
        if not 0 < consumed < budget:
            raise ValueError("Checkpoint outside the requested swimmer budget")
        if not (path.with_suffix("") / "screen.json").exists() and row["state"] == "checkpoint":
            break
        _screen(path, step)
        history = read_json_object(run / "batch.json")
        if history is None:
            settings = read_json_object(run / "settings.json") or {}
            history = {
                **storage.identity,
                "initial_decisions": initial,
                "parent_checkpoint_sha256": settings.get("parent_checkpoint_sha256"),
                "resumptions": [],
            }
            atomic_write_json(run / "batch.json", history)
        if history["initial_decisions"] != initial:
            raise ValueError("Swimmer training target changed on resume")
        verified = storage.snapshot(consumed, checkpoint=path.relative_to(run))
        if isinstance(storage.client, Bucket) and not verified:
            raise ValueError("Swimmer checkpoint exceeds the recovery limit")
        saved = consumed
    return saved


def _continue(storage, config, saved):
    run = storage.run
    record = read_json_object(run / "batch.json") or {}
    if any(record.get(k) != v for k, v in storage.identity.items()):
        raise ValueError("Missing or mismatched swimmer recovery settings")
    step = record["initial_decisions"] + saved
    policy = run / "checkpoints" / f"{config.behavior}-{step}.zip"
    screen = _screen(policy, step)
    record["resumptions"].append({"after": saved, "parent_checkpoint_sha256": screen["checkpoint_sha256"]})
    atomic_write_json(run / "batch.json", record)
    return replace(config, checkpoint_path=str(policy), total_timesteps=storage.identity["budget"] - saved)


def _verify(run, config, budget):
    saved_reports.validate_report(run, ModelId(config.species, "anatomical"), config.behavior)
    screen = read_json_object(run / "screen.json") or {}
    if (
        not read_json_object(run / SUMMARY)
        or screen.get("seeds") != [int(seed) for seed in config.eval_seeds.split()]
        or screen.get("record_forces") is not config.record_forces
        or not screen.get("checkpoint_sha256")
    ):
        raise ValueError("Incomplete or mismatched swimmer screen")
    trained = 0
    if budget:
        progress = read_json_object(run / "progress.json") or {}
        if (
            progress.get("state") != "complete"
            or progress["total_decisions"] != screen["total_decisions"]
            or progress["total_decisions"] < progress["target_decisions"]
            or sha256_hex(run / f"{config.behavior}.zip") != screen["checkpoint_sha256"]
        ):
            raise ValueError("Incomplete swimmer training or mismatched final policy")
        # PPO finishes the last rollout. Exclude steps already present in an external policy.
        trained = budget + progress["total_decisions"] - progress["target_decisions"]
    print(f"Experimental swimmer screen complete · {screen['total_decisions']:,} total decisions", flush=True)
    return trained


def run_screen(session_type, storage, targets, config, saved, sealed, resume):
    run = storage.run
    budget = storage.identity["budget"]
    if not sealed:
        run.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=run.parent) as temp:
            settings = config
            if resume:
                if not 0 < saved < budget:
                    raise ValueError("No remaining swimmer training budget")
                settings = _continue(storage, config, saved)
            elif config.checkpoint_path:
                policy = _download(storage.client, targets, checkpoint_source(config), Path(temp))
                settings = replace(config, checkpoint_path=str(policy))
            session = session_type(storage, settings, saved)
            session.run()
            session.report()
        history = read_json_object(run / "batch.json") or storage.identity
        atomic_write_json(run / "batch.json", {**history, "resumed_after": saved})
        if resume:
            report = run / "reports/summary.md"
            atomic_write_text(
                report,
                report.read_text(encoding="utf-8") + f"\nResumed after {saved:,} of {budget:,} requested decisions. "
                "Ranking includes recovered screens. Training and learning logs cover only the latest segment.\n",
            )
    trained = _verify(run, config, budget)
    if not sealed:
        storage.snapshot(trained, final=True)
    storage.publish()
