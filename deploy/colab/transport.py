"""Isolate the optional Google Colab CLI and its process-wide authentication state."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Slot:
    name: str | None
    hardware: str
    fingerprint: str


@dataclass(frozen=True)
class Inventory:
    balance: float
    rate: float
    slots: list[Slot]


def _inventory(state) -> Inventory:
    # "colab sessions" prunes the local store. Read the server directly, including
    # assignments made outside this CLI, and expose only a hash of each endpoint.
    assignments = state.client.list_assignments()
    usage = state.client.get_consumption_user_info()
    names = {s.endpoint: s.name for s in state.store.list().values()}
    slots = []
    for item in assignments:
        hardware = item.accelerator.value
        if item.variant.name == "DEFAULT":
            hardware = "CPU_HIGH" if item.machine_shape.name == "HIGH_RAM" else "CPU"
        fingerprint = hashlib.sha256(item.endpoint.encode()).hexdigest()
        slots.append(Slot(names.get(item.endpoint), hardware, fingerprint))
    balance, rate = usage.paid_compute_units_balance, usage.consumption_rate_hourly
    if len(slots) != usage.assignments_count or len({s.fingerprint for s in slots}) != len(slots):
        raise RuntimeError("Inconsistent Colab assignment counts")
    if not math.isfinite(balance) or not math.isfinite(rate):
        raise RuntimeError("Invalid Colab usage data")
    return Inventory(balance, rate, slots)


class _MountResult:
    """Keep the CLI's consent URL and response body out of its history files."""

    mounted = False

    def log_event(self, name, event, data):
        if event == "automation_result":
            outputs = data["outputs"]
            self.mounted = any("MESOZOIC_DRIVE_READY" in out.get("text", "") for out in outputs) and not any(
                out.get("output_type") == "error" for out in outputs
            )


_MOUNT = """\
import os
from google.colab import drive
drive.mount('/content/drive', timeout_ms=540000)
if os.path.ismount('/content/drive') and os.path.isdir('/content/drive/MyDrive'):
    print('MESOZOIC_DRIVE_READY')
"""


def _helper(auth: str, mount_session: str | None = None) -> None:
    # Only these two operations need the pinned package's Python APIs.
    from colab_cli.auth import AuthProvider
    from colab_cli.commands.automation import run_automation
    from colab_cli.common import state

    state.auth_provider = AuthProvider(auth)
    if mount_session is None:
        print(json.dumps(asdict(_inventory(state))))
        return
    # Native Drive consent uses the controlling terminal. In CLI 0.8.1 a
    # kernel error during drivemount can still produce a zero exit code.
    result = _MountResult()
    state._history = result
    run_automation(mount_session, "drivemount", _MOUNT, allow_stdin=True, path="/content/drive", timeout=600)
    if not result.mounted:
        raise SystemExit(1)


def _session(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("A specific Colab session name is required")
    return name


class Colab:
    def __init__(self, auth: str):
        if auth not in ("adc", "oauth2"):
            raise ValueError("Use an existing adc or oauth2 login")
        self.auth = auth

    def _command(self, operation: str, name: str, *args: str) -> list[str]:
        return [
            sys.executable,
            "-I",
            "-m",
            "colab_cli.cli",
            "--auth",
            self.auth,
            operation,
            "-s",
            _session(name),
            *args,
        ]

    @staticmethod
    def _run(cmd: list[str], *, timeout: int = 90, interactive: bool = False) -> subprocess.CompletedProcess:
        env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"}
        if interactive:
            # jupyter-kernel-client defaults to 10s, too short for a cold GPU.
            env.setdefault("REQUEST_TIMEOUT", "120")
        try:
            return subprocess.run(
                cmd,
                env=env,
                stdin=None if interactive else subprocess.DEVNULL,
                stdout=None if interactive else subprocess.PIPE,
                stderr=subprocess.DEVNULL if interactive else subprocess.STDOUT,
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise RuntimeError("Colab command outcome unknown. Check live assignments before continuing.") from None

    def inventory(self) -> Inventory:
        try:
            installed = version("google-colab-cli")
        except PackageNotFoundError:
            installed = None
        if installed != "0.8.1":
            raise RuntimeError("Install deploy/colab/requirements.txt in a dedicated Python 3.12+ environment")
        proc = self._run([sys.executable, "-I", __file__, self.auth])
        if proc.returncode:
            raise RuntimeError("Cannot confirm Colab assignments and credit balance. Check CLI login and usage.")
        try:
            # OAuth keyring warnings can precede the helper's single JSON line.
            data = json.loads(proc.stdout.splitlines()[-1])
            return Inventory(data["balance"], data["rate"], [Slot(**s) for s in data["slots"]])
        except (ValueError, KeyError, TypeError, IndexError):
            raise RuntimeError("Invalid Colab inventory response") from None

    def allocate(self, name: str, hardware: str) -> bool:
        flags = {"CPU": [], "CPU_HIGH": ["--high-mem"], "L4": ["--gpu", "L4"], "T4": ["--gpu", "T4"]}
        if hardware not in flags:
            raise ValueError("Unknown Colab hardware selection")
        proc = self._run(self._command("new", name, *flags[hardware]), timeout=180)
        if proc.returncode == 0:
            return True
        # A proxy timeout or 5xx can follow a successful assignment.
        if proc.returncode == 1 and any(
            line.startswith((b"[colab] Allocation refused", b"[colab] Backend rejected accelerator"))
            for line in proc.stdout.splitlines()
        ):
            return False
        raise RuntimeError("Colab allocation uncertain. Check assignments before requesting another runtime.")

    def mount(self, name: str) -> None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise RuntimeError("Drive authorization needs an interactive terminal")
        if self._run(
            [sys.executable, "-I", __file__, self.auth, _session(name)], timeout=660, interactive=True
        ).returncode:
            raise RuntimeError("Could not confirm the Drive mount")

    def submit(self, name: str, script: Path, log: Path) -> None:
        if script.suffix != ".py" or not script.is_file():
            raise ValueError("Expected one generated Python script")
        cmd = self._command("exec", name, "--timeout", "0", "-f", str(script))
        with open(log, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as output:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env={"REQUEST_TIMEOUT": "120", **os.environ, "PYTHONUNBUFFERED": "1"},
            )

    def read_json(self, name: str, path: str) -> dict | None:
        if not path.startswith("/content/") or ".." in Path(path).parts or not path.endswith(".json"):
            raise ValueError("Expected an absolute Colab JSON file path")
        with TemporaryDirectory() as directory:
            dest = Path(directory) / "status.json"
            if self._run(self._command("download", name, path, str(dest))).returncode:
                return None
            try:
                data = json.loads(dest.read_bytes())
            except (OSError, ValueError):
                return None
            return data if isinstance(data, dict) else None

    def stop(self, name: str) -> None:
        if self._run(self._command("stop", name)).returncode:
            raise RuntimeError("Colab did not confirm release of the unsubmitted runtime")


if __name__ == "__main__":
    _helper(*sys.argv[1:])
