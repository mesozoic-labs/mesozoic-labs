"""Checkpoint locally trained runs and publish a Colab-compatible tree to Cloud Storage."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from environments.shared.file_io import read_json_object, sha256_hex
from environments.shared.run_layout import DEFAULT_MANIFEST_NAME, PUBLICATION_DIRNAME, REPORTS_DIRNAME

from . import timing
from .archives import unpack_run
from .recipe import MAX_ARCHIVE_BYTES, valid_run_name
from .storage import checkpoint_files, run_files

ROOT = "mesozoic-labs"
MANIFEST = f"{PUBLICATION_DIRNAME}/{DEFAULT_MANIFEST_NAME}"


def archives(bucket, tree):
    """Only a manifest published last makes a run visible to sibling discovery."""
    prefix = f"{ROOT}/logs/{tree}/"
    runs = {}
    for entry in bucket.list(prefix):
        name, _, child = entry["name"].removeprefix(prefix).partition("/")
        if child and valid_run_name(name):
            runs.setdefault(name, {})[child] = entry
    result = {name: [items] for name, items in runs.items() if MANIFEST in items}
    prefix = f"{ROOT}/imports/{tree}/"
    for entry in bucket.list(prefix):
        name = entry["name"].removeprefix(prefix)
        if name.endswith(".zip") and valid_run_name(name[:-4]):
            result.setdefault(name[:-4], []).append(entry)
    return result


class GCSStorage:
    def __init__(self, bucket, run_dir, identity, *, final_only=False, marker=MANIFEST):
        self.client = bucket
        self.run = run_dir
        self.identity = identity
        self.target = identity["tree"]
        self.final_only = final_only
        self.marker = marker
        self.previous_screen = None
        self.recovery = f"{ROOT}/recovery/{self.target}/{self.run.name}/"
        self.prefix = f"{ROOT}/logs/{self.target}/{self.run.name}/"
        self.sealed_files = None

    def open(self, resume):
        if resume and self.final_only:
            raise ValueError("Final-only jobs have no recovery snapshots")
        imported = f"{ROOT}/imports/{self.target}/{self.run.name}.zip"
        if any(item["name"] == imported for item in self.client.list(imported)):
            raise FileExistsError("Run ID reserved for an imported Colab run")
        existing = self.client.list(self.prefix)
        if existing and (not resume or any(item["name"] == self.prefix + self.marker for item in existing)):
            raise FileExistsError("Run ID in use. Never overwrite published output.")
        if not resume and self.client.list(self.recovery):
            raise FileExistsError("Recovery data already exists. Use resume or choose a fresh ID.")

    def _snapshot_files(self, final):
        # A multi-stage quick test can already have a sealed prerequisite.
        # Its declared files and generated media must survive a restart.
        manifest = read_json_object(self.run / MANIFEST) if not final else None
        sealed = {item["path"] for item in manifest["files"]} if manifest else set()
        for name, file in run_files(self.run):
            parts = Path(name).parts
            events = "tensorboard" in parts or file.name.startswith("events.out.tfevents")
            if not final and ((not manifest and parts[0] == REPORTS_DIRNAME) or (events and name not in sealed)):
                continue
            yield name, file

    def _oversized(self, files, step, final):
        if final:
            from . import sealed

            self.sealed_files = sealed.save(self, files, step, MAX_ARCHIVE_BYTES)
        else:
            print(
                f"WARNING: Skipped oversized GCS recovery ZIP at {step:,} steps. "
                "Training continues. Recovery requires a previous verified snapshot or a fresh run ID.",
                flush=True,
            )

    def snapshot(self, step, final=False, *, checkpoint=None):
        if self.final_only:
            return
        files = (
            list(self._snapshot_files(final))
            if checkpoint is None
            else list(checkpoint_files(self.run, checkpoint, final))
        )
        if not files:
            raise ValueError("Cannot snapshot an empty run")
        # Avoid compressing a multi-GiB tree that cannot be restored, especially
        # on every subsequent save. A later save can fit again after pruning.
        if sum(file.stat().st_size for _, file in files) > MAX_ARCHIVE_BYTES:
            self._oversized(files, step, final)
            return
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.zip"
            with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                record = dict(identity=self.identity, step=step, final=final)
                if checkpoint is not None:
                    record["previous_screen"] = self.previous_screen
                archive.comment = json.dumps(record).encode()
                for name, file in files:
                    archive.write(file, name)
            size = path.stat().st_size
            if size > MAX_ARCHIVE_BYTES or sum(item.file_size for item in archive.filelist) > MAX_ARCHIVE_BYTES:
                self._oversized(files, step, final)
                return
            name = f"{self.recovery}{time.time_ns()}-{step}.zip"
            self.client.upload(name, path)
            if checkpoint is not None:
                self.previous_screen = (name, sha256_hex(path))
            print(f"Verified GCS snapshot at {step:,} steps ({size:,} bytes)", flush=True)
            return True

    def _restore_screens(self, entries, entry, path, folder, record):
        """Follow only the verified ancestry of the restored screen, never a discarded branch."""
        self.previous_screen = (entry["name"], sha256_hex(path))
        by_name = {e["name"]: e for e in entries}
        while record["previous_screen"] is not None:
            name, digest = record["previous_screen"]
            item = by_name.get(name)
            if not item or int(item["size"]) > MAX_ARCHIVE_BYTES or item.get("metadata", {}).get("sha256") != digest:
                raise ValueError("Missing or mismatched swimmer evidence")
            self.client.download(item, path)
            _, comment = unpack_run(path, folder, include=lambda p: p.parts[0] == "checkpoints")
            parent = json.loads(comment)
            if parent["identity"] != self.identity or parent["final"] or not 0 < parent["step"] < record["step"]:
                raise ValueError("Invalid swimmer evidence chain")
            record = parent

    def restore(self):
        if self.run.exists():
            raise FileExistsError("Restore requires an empty local run directory")
        self.run.parent.mkdir(parents=True, exist_ok=True)
        entries = self.client.list(self.recovery)
        seals = [entry for entry in entries if entry["name"].startswith(self.recovery + "sealed-")]
        if seals:
            from . import sealed

            if len(seals) != 1:
                raise RuntimeError("Conflicting sealed inventories")
            step, self.sealed_files = sealed.restore(self, entries, seals[0], MAX_ARCHIVE_BYTES)
            return step, True
        for entry in sorted(entries, key=lambda item: item["name"], reverse=True):
            if not entry["name"].endswith(".zip"):
                continue
            with TemporaryDirectory(dir=self.run.parent) as tmp:
                path = Path(tmp) / "snapshot.zip"
                folder = Path(tmp) / "run"
                try:
                    if int(entry["size"]) > MAX_ARCHIVE_BYTES:
                        raise ValueError("Oversized snapshot")
                    self.client.download(entry, path)
                    names, comment = unpack_run(path, folder)
                    record = json.loads(comment)
                    if (
                        not names
                        or not isinstance(record, dict)
                        or type(record["step"]) is not int
                        or record["step"] < 0
                        or not isinstance(record["final"], bool)
                    ):
                        raise ValueError("Invalid snapshot")
                    if record["identity"] != self.identity:
                        raise RuntimeError("Recovery requires the original image, species, tree, seed and settings")
                except (ValueError, KeyError):
                    print("Invalid GCS snapshot. Trying the previous verified copy.", flush=True)
                    continue
                # Retraining from a periodic backup cannot reproduce the exact bytes
                # of immutable files that were already staged for publication.
                if not record["final"] and self.client.list(self.prefix):
                    raise RuntimeError("Partial upload without a sealed snapshot. Start with a fresh run ID.")
                if "previous_screen" in record:
                    self._restore_screens(entries, entry, path, folder, record)
                folder.rename(self.run)
                return record["step"], record["final"]
        raise RuntimeError("No verified recovery snapshot available. Start with a fresh run ID.")

    @timing.timed_publication
    def publish(self):
        from . import sealed

        files = dict(run_files(self.run))
        if self.marker not in files:
            raise ValueError("Cannot publish an unsealed run")
        if self.sealed_files is not None and sealed.inventory(files.items()) != self.sealed_files:
            raise ValueError("Local output differs from the sealed inventory")
        marker = files.pop(self.marker)
        pending = {item["name"].removeprefix(self.prefix): item for item in self.client.list(self.prefix)}
        if pending.keys() - files.keys():
            raise FileExistsError("Published marker or unexpected files in run tree")
        for name, file in files.items():
            if name not in pending:
                self.client.upload(self.prefix + name, file)
            elif not self.client.matches(pending[name], file):
                raise FileExistsError("Staged output differs from the sealed run")
        self.client.upload(self.prefix + self.marker, marker)
        print(f"Published {len(files) + 1} verified files to Cloud Storage under {self.prefix}", flush=True)
