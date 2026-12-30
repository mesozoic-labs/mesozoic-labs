"""Follow a bounded chain on the operator machine. Workers need no submission privileges."""

import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.reporting.run_index import build_model_index
from environments.shared.result_bundle import load_provenance
from environments.shared.species_names import require_model_id
from environments.shared.stage_manifest import load_stage_manifest

from .bucket import Bucket
from .parents import stage_batch_records
from .recipe import destination, valid_run_name
from .timing import HOUR, inherited_hours


def verified_handoff(bucket, labels, parent):
    """Require the exact requested deliverable, even when Batch reports success."""
    species, target, run_id = labels["species"], labels["behavior"], labels["run"]
    if not valid_run_name(run_id):
        raise ValueError("Invalid Batch run ID")
    tree = destination(species, "certify")
    with TemporaryDirectory() as tmp:
        run = Path(tmp) / tree / run_id
        manifest, source = stage_batch_records(bucket, tree, run)
        if manifest["status"] != "complete":
            raise ValueError(f"{run_id} did not certify {target} ({manifest['status']})")
        # Same summary, verdict, lineage, exclusions and pilot checks as the seed recount.
        (row,) = build_model_index(run.parent.parent)
        provenance = load_provenance(run)
        if (
            row["target"] != target
            or target not in row["certified"]
            or row["stranded"]
            or provenance.get("run_kind") != "certify"
            or provenance["training_seed"] != int(labels["seed"])
        ):
            raise ValueError(f"No matching certified {target} for {run_id} seed {labels['seed']}")
        stages = load_stage_manifest(require_model_id(species, "anatomical"))
        if parent:
            ancestor = stages.parent_of(target)
            record = provenance["ancestors"].get(ancestor.key) if ancestor else None
            if not record or any(record.get(key) != value for key, value in parent.items()):
                raise ValueError(f"{run_id} did not inherit the pinned checkpoint pair")
        selected = provenance["selected_checkpoints"][stages.by_id(target).key]
        hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
        for kind in ("model", "normalization"):
            path = selected[f"{kind}_path"]
            if not path or hashes.get(path) != selected[f"{kind}_hash"]:
                raise ValueError(f"{run_id} published a different {kind} than its verdict")
            # Bucket.download checks bytes against the GCS generation and digest
            # we just matched to the seal. Never deserialize on the operator.
            bucket.download(source[path], Path(tmp) / kind)
        return {
            "run_id": run_id,
            "model_hash": selected["model_hash"],
            "normalization_hash": selected["normalization_hash"],
        }


def _wait(deploy, job_id, spec):
    task = spec["taskGroups"][0]["taskSpec"]
    # Allow one extra day for queueing. Timeout stops only the watcher.
    deadline = time.monotonic() + (inherited_hours(task["maxRunDuration"]) + 24) * HOUR
    previous = None
    failures = 0
    while time.monotonic() < deadline:
        try:
            actual = json.loads(deploy.gcloud("describe", job_id))
        except subprocess.CalledProcessError:
            failures += 1
            if failures > 3:
                raise
            print(f"Could not read {job_id}. Retrying in one minute.", flush=True)
            time.sleep(60)
            continue
        failures = 0
        current = actual["taskGroups"][0]["taskSpec"]
        container = current["runnables"][0]["container"]
        if (
            any(actual["labels"].get(k) != v for k, v in spec["labels"].items())
            or current["environment"] != deploy.environment
            or actual["allocationPolicy"]["serviceAccount"]["email"] != deploy.service_account["email"]
            or current["maxRunDuration"] != task["maxRunDuration"]
            or current["runnables"][0].get("environment") != task["runnables"][0]["environment"]
            or any(container.get(k) != v for k, v in task["runnables"][0]["container"].items())
        ):
            raise ValueError(f"Batch job {job_id} does not match the planned recipe")
        state = actual["status"]["state"]
        if state != previous:
            print(f"{job_id} · {state}", flush=True)
            previous = state
        if state == "SUCCEEDED":
            return
        if state not in {"QUEUED", "SCHEDULED", "RUNNING"}:
            raise ValueError(f"Batch job {job_id} stopped in {state}")
        time.sleep(60)
    raise TimeoutError(f"Stopped watching {job_id}. Check Batch before reattaching.")


def run(deploy, jobs, *, watch):
    bucket = Bucket.connect(deploy.bucket)
    parent = None
    for index, (job_id, spec) in enumerate(jobs):
        labels = spec["labels"]
        print(f"Watching {job_id} · {labels['behavior']}", flush=True)
        if index or not watch:
            try:
                deploy.gcloud("submit", job_id, "--config=-", data=json.dumps(spec))
            except subprocess.CalledProcessError:
                # A concurrent watcher or a lost response may have already created this ID.
                # Never choose a different ID. _wait accepts only a matching job.
                print(f"Submission unconfirmed. Checking for an existing {job_id}.", flush=True)
        _wait(deploy, job_id, spec)
        parent = verified_handoff(bucket, labels, parent)
        print(f"Certified {labels['behavior']} · {parent['run_id']}", flush=True)
