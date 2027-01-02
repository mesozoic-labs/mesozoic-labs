"""Local journal and serialized admission for Colab notebook attempts (POSIX host)."""

import fcntl
import json
import math
import os
import secrets
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from .plan import Job, identifier
from .transport import Colab, Inventory, Slot

HARDWARE = ("L4", "T4", "CPU_HIGH", "CPU")
STATUS_FILE = "/content/mesozoic-status.json"


@dataclass(frozen=True)
class Limits:
    hardware: tuple[str, ...] = HARDWARE[:3]
    max_sessions: int = 3
    min_units: float = 0

    def __post_init__(self):
        if (
            not self.hardware
            or not set(self.hardware) <= set(HARDWARE)
            or len(set(self.hardware)) != len(self.hardware)
        ):
            raise ValueError("Choose distinct hardware options")
        if not 1 <= self.max_sessions <= 3 or not math.isfinite(self.min_units) or self.min_units < 0:
            raise ValueError("Use 1–3 sessions and a nonnegative credit reserve")

    def available(self, inventory: Inventory) -> list[str]:
        if inventory.balance <= self.min_units or len(inventory.slots) >= self.max_sessions:
            return []
        # Reserve at most one accelerator across the account, including other clients.
        busy = any(slot.hardware not in ("CPU_HIGH", "CPU") for slot in inventory.slots)
        return [hw for hw in self.hardware if not busy or hw.startswith("CPU")]


class Store:
    """One account per state directory. Never import sessions from the CLI's cache."""

    def __init__(self, root: Path):
        self.root = root

    @contextmanager
    def lock(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another launcher is using this queue") from None
            yield

    def load(self, run_id: str) -> dict:
        path = self.root / f"{identifier(run_id)}.json"
        record = json.loads(path.read_text())
        if record["job"]["run_id"] != run_id:
            raise ValueError("Journal contains a different run ID")
        return record

    def save(self, record: dict):
        path = self.root / f"{identifier(record['job']['run_id'])}.json"
        temp = path.with_suffix(".tmp")
        with temp.open("w") as out:
            json.dump(record, out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        temp.replace(path)

    def register(self, jobs: list[Job], auth: str):
        for job in jobs:
            try:
                record = self.load(job.run_id)
            except FileNotFoundError:
                self.save({"job": asdict(job), "auth": auth, "attempts": []})
            else:
                if record["job"] != asdict(job) or record["auth"] != auth:
                    raise ValueError(
                        f"{job.run_id} has different settings, revision or login method. Check the campaign."
                    )

    def log(self, run_id, attempt):
        return self.root / f"{identifier(run_id)}-{attempt}.log"


def owned(inv: Inventory, slot: Slot) -> bool:
    return [s for s in inv.slots if s.name == slot.name] == [slot]


def last_event(log: Path) -> dict:
    """Ignore arbitrary CLI output, including secrets and partial lines."""
    if not log.exists():
        return {}
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 256 * 1024))
        for line in reversed(stream.read().splitlines()):
            if line.startswith(b"MESOZOIC_STATUS "):
                try:
                    value = json.loads(line.split(b" ", 1)[1])
                except ValueError:
                    continue
                if isinstance(value, dict):
                    return value
    return {}


def matches(row: dict, job: Job, number: int) -> bool:
    return (row.get("run_id"), row.get("attempt"), row.get("revision")) == (job.run_id, number, job.revision)


def observe(store: Store, record: dict, client: Colab, inv: Inventory | None, drive: Path | None = None) -> dict:
    job = Job(**record["job"])
    number = len(record["attempts"])
    info = {"run_id": job.run_id, "attempt": number}
    if reservation := record.get("reservation"):
        return dict(info, status="check_allocation", session=reservation["name"])
    if not number:
        return dict(info, status="queued")
    entry = record["attempts"][-1]
    slot = Slot(**entry["slot"])
    info.update(session=slot.name, hardware=slot.hardware)
    if (
        inv
        and any(s.name == slot.name or s.fingerprint == slot.fingerprint for s in inv.slots)
        and not owned(inv, slot)
    ):
        return dict(info, status="check_ownership")
    active = inv is not None and owned(inv, slot)
    sources = [last_event(store.log(job.run_id, number))]
    if drive:
        receipt = drive / "mesozoic-labs" / "colab-runs" / job.run_id / f"{number}.json"
        if receipt.exists():
            try:
                sources.append(json.loads(receipt.read_text()))
            except (OSError, ValueError):
                return dict(info, status="check_receipt")
    if active:
        sources.append(client.read_json(slot.name, STATUS_FILE) or {})
    rows = [row for row in sources if row]
    if any(
        not isinstance(row, dict) or not matches(row, job, number) or not isinstance(row.get("utc"), str)
        for row in rows
    ):
        return dict(info, status="check_identity")
    latest = max(rows, key=lambda r: (r.get("event") == "failed", r["utc"]), default={})
    for field in (
        "event",
        "state",
        "utc",
        "stage",
        "steps",
        "target",
        "unit",
        "steps_per_second",
        "latest_checkpoint",
        "certification_status",
        "replicated",
        "path",
        "error",
    ):
        if latest.get(field) is not None:
            info[field] = latest[field]
    if inv is None:
        return dict(info, status="offline_snapshot")
    info["active"] = active
    if latest.get("event") == "failed":
        return dict(info, status="failed")
    if latest.get("event") == "verified":
        return dict(info, status="finishing" if active else "verified_and_released")
    # Never call an absent VM a successful run without a verification marker.
    if active:
        return dict(info, status="active")
    interrupted = latest.get("event") == "training" and latest.get("state") in ("training", "checkpoint")
    return dict(info, status="review_interruption" if interrupted else "released_unverified")


def _allocate(store, record, client, limits):
    name = "meso-" + secrets.token_hex(10)
    for hardware in limits.hardware:
        before = client.inventory()
        if hardware not in limits.available(before):
            continue
        if any(s.name == name for s in before.slots):
            raise RuntimeError("Session name collision")
        record["reservation"] = {"name": name, "hardware": hardware}
        store.save(record)
        created = client.allocate(name, hardware)
        after = client.inventory()
        added = [s for s in after.slots if s.fingerprint not in {old.fingerprint for old in before.slots}]
        if created and len(added) == 1 and added[0].name == name and owned(after, added[0]):
            return added[0]
        if created or added or set(before.slots) != set(after.slots):
            raise RuntimeError(f"Uncertain Colab allocation for {name}. Check the account before retrying.")
        # Only a definitive refusal with unchanged inventory permits a fallback.
        del record["reservation"]
        store.save(record)
    return None


def _admit(client, slot, limits):
    live = client.inventory()
    if not owned(live, slot):
        raise RuntimeError("Colab assignment identity changed")
    others = Inventory(live.balance, live.rate, [s for s in live.slots if s != slot])
    if slot.hardware not in limits.available(others):
        raise RuntimeError("Capacity or credit limit changed before submission")


def submit(
    store: Store, record: dict, script: str, client: Colab, limits: Limits, *, after: int, drive: Path | None = None
) -> bool:
    """Caller holds the queue lock. False means no allocation. Never retry an ambiguous submission."""
    job = Job(**record["job"])
    number = after + 1
    if record.get("reservation") or len(record["attempts"]) != after:
        raise RuntimeError("Review prior allocation or attempt before continuing")
    if record["auth"] != client.auth:
        raise ValueError("Use the original login method")
    if after:
        report = observe(store, record, client, client.inventory(), drive)
        if report["status"] != "review_interruption":
            raise RuntimeError("Only a released, interrupted attempt is eligible for resume")
    path = store.root / f"{job.run_id}-{number}.py"
    log = store.log(job.run_id, number)
    if log.exists():
        raise RuntimeError("Review existing attempt log before submitting")
    path.write_text(script)
    slot = _allocate(store, record, client, limits)
    if slot is None:
        return False
    try:
        if slot.hardware != record["reservation"]["hardware"]:
            raise RuntimeError("Colab assigned different hardware")
        _admit(client, slot, limits)
        client.mount(slot.name)
        _admit(client, slot, limits)
    except (Exception, KeyboardInterrupt):
        # No notebook could have started. Only release our own newly obtained VM.
        if owned(client.inventory(), slot):
            client.stop(slot.name)
            if not owned(client.inventory(), slot):
                del record["reservation"]
                store.save(record)
        raise
    # Commit the attempt first. A crash, dropped WebSocket or detached CLI exit
    # after this point is never grounds for another automatic submission or stop.
    record["attempts"].append({"slot": asdict(slot), "submitted": datetime.now(timezone.utc).isoformat()})
    del record["reservation"]
    store.save(record)
    client.submit(slot.name, path, log)
    if not owned(client.inventory(), slot):
        raise RuntimeError("Session vanished after submission. Check status and Drive.")
    for _ in range(30):
        row = last_event(log)
        if row:
            if not matches(row, job, number) or row.get("event") == "failed":
                raise RuntimeError("Check notebook startup and Drive before proceeding")
            return True
        time.sleep(2)
    raise RuntimeError("No notebook acknowledgement yet. Check status before proceeding. Do not resubmit.")
