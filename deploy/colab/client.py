"""Observe the detached local Colab CLI independently of the remote notebook.

Only the supervisor writes the heartbeat. It watches its own child rather
than looking up a saved PID, which the host could have reused. It never
contacts a runtime, tries to reconnect, or starts a second execution.
"""

import json
import os
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

_INTERVAL = 30
_STALE = 120


def _record(log: Path, state: str, code: int | None = None) -> None:
    row: dict[str, str | int] = {"state": state, "utc": datetime.now(timezone.utc).isoformat()}
    if code is not None:
        row["exit_code"] = code
    # Never persist argv, exception messages, credentials or stderr here.
    with NamedTemporaryFile(mode="w", dir=log.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(row, file)
            file.flush()
            temp.replace(log.with_name(log.name + ".client"))
        finally:
            temp.unlink(missing_ok=True)


def client_status(log: Path) -> dict:
    """Return local process evidence only. Even exit code 0 cannot prove notebook success."""
    try:
        row = json.loads(log.with_name(log.name + ".client").read_text())
        stamp = datetime.fromisoformat(row["utc"])
        age = (datetime.now(timezone.utc) - stamp).total_seconds()
        state = row["state"]
        if age < -_INTERVAL or state not in ("running", "exited", "launch_failed"):
            return {"state": "unknown"}
        result = {"state": state, "utc": stamp.isoformat()}
        if state == "running" and age > _STALE:
            result["state"] = "stale"
        if state == "exited":
            if type(row["exit_code"]) is not int:
                return {"state": "unknown"}
            result["exit_code"] = row["exit_code"]
        return result
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return {"state": "unknown"}


def start_client(cmd: list[str], log: Path, env: dict[str, str]) -> None:
    """Launch a single supervised command in a new session with a private stdout log."""
    if log.with_name(log.name + ".client").exists():
        raise FileExistsError("Existing client observation for this attempt")
    with open(log, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
        subprocess.Popen(
            [sys.executable, "-I", __file__, str(log.absolute()), *cmd],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )


def _supervise(log: Path, cmd: list[str]) -> None:
    # Inherit the detached session, working directory, environment and private log.
    try:
        child = subprocess.Popen(cmd)
    except OSError:
        _record(log, "launch_failed")
        return
    while True:
        # Temporary local write failures must not interrupt a submitted notebook.
        with suppress(OSError):
            _record(log, "running")
        try:
            code = child.wait(timeout=_INTERVAL)
        except subprocess.TimeoutExpired:
            continue
        _record(log, "exited", code)
        return


if __name__ == "__main__":
    _supervise(Path(sys.argv[1]), sys.argv[2:])
