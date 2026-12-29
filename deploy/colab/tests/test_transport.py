"""Offline contract tests for the CLI adapter. Never contact a Colab account."""

import json
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deploy.colab import transport
from deploy.colab.transport import Colab


@pytest.fixture(autouse=True)
def commands(monkeypatch):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b""))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("Unexpected client")))
    return run


def test_inventory_counts_unknown_runtimes_without_sync(monkeypatch, commands):
    def slot(endpoint, hardware, shape):
        return SimpleNamespace(
            endpoint=endpoint,
            variant=SimpleNamespace(name="DEFAULT" if hardware == "NONE" else "GPU"),
            accelerator=SimpleNamespace(value=hardware),
            machine_shape=SimpleNamespace(name=shape),
        )

    assignments = [slot("remote-id", "A100", "STANDARD"), slot("local-id", "NONE", "HIGH_RAM")]
    usage = SimpleNamespace(assignments_count=2, paid_compute_units_balance=4.5, consumption_rate_hourly=1.2)
    state = Mock()
    state.store.list.return_value = {"own": SimpleNamespace(endpoint="local-id", name="own")}
    state.client.list_assignments.return_value = assignments
    state.client.get_consumption_user_info.return_value = usage
    snapshot = transport._inventory(state)
    assert [(s.name, s.hardware) for s in snapshot.slots] == [(None, "A100"), ("own", "CPU_HIGH")]
    assert "local-id" not in repr(snapshot) and "remote-id" not in repr(snapshot)
    assert snapshot.slots[0].fingerprint != snapshot.slots[1].fingerprint
    state.sync_sessions.assert_not_called()
    state.store.add.assert_not_called()
    state.store.remove.assert_not_called()
    monkeypatch.setattr(transport, "version", lambda pkg: "0.8.1")
    commands.return_value.stdout = b"keyring unavailable\n" + json.dumps(transport.asdict(snapshot)).encode()
    assert Colab("adc").inventory() == snapshot
    usage.assignments_count = 1
    with pytest.raises(RuntimeError, match="Inconsistent"):
        transport._inventory(state)
    usage.assignments_count = 2
    usage.paid_compute_units_balance = float("nan")
    with pytest.raises(RuntimeError, match="Invalid"):
        transport._inventory(state)


def test_inventory_requires_matching_optional_dependency(monkeypatch, commands):
    monkeypatch.setattr(transport, "version", Mock(side_effect=transport.PackageNotFoundError()))
    with pytest.raises(RuntimeError, match="requirements"):
        Colab("oauth2").inventory()
    commands.assert_not_called()


@pytest.mark.parametrize(
    ("hardware", "flags"), [("L4", ["--gpu", "L4"]), ("T4", ["--gpu", "T4"]), ("CPU_HIGH", ["--high-mem"]), ("CPU", [])]
)
def test_no_duplicate_assignment_or_automatic_retries(hardware, flags, commands):
    assert Colab("adc").allocate("one", hardware)
    commands.assert_called_once()
    assert commands.call_args.args[0][3:] == ["colab_cli.cli", "--auth", "adc", "new", "-s", "one", *flags]
    assert commands.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert commands.call_args.kwargs["stdin"] == subprocess.DEVNULL


def test_only_definite_refusals_allow_fallback(commands):
    cli = Colab("adc")
    for refusal in (b"Allocation refused (precondition failed)", b"Backend rejected accelerator 'L4'."):
        commands.return_value = subprocess.CompletedProcess([], 1, b"[colab] " + refusal)
        assert not cli.allocate("one", "L4")
    commands.return_value = subprocess.CompletedProcess([], 1, b"[colab] Backend returned HTTP 503. Private data")
    with pytest.raises(RuntimeError, match="uncertain") as failure:
        cli.allocate("one", "L4")
    assert "Private" not in str(failure.value)
    commands.side_effect = subprocess.TimeoutExpired([], timeout=1)
    with pytest.raises(RuntimeError, match="unknown"):
        cli.allocate("one", "T4")
    assert commands.call_count == 4


def test_mount_is_interactive_without_recording_consent(commands, monkeypatch):
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: False))
    with pytest.raises(RuntimeError, match="terminal"):
        Colab("adc").mount("one")
    commands.assert_not_called()
    monkeypatch.setattr(sys, "stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", Mock(isatty=lambda: True))
    Colab("adc").mount("one")
    assert commands.call_args.kwargs["stdout"] is None
    assert commands.call_args.kwargs["stdin"] is None
    commands.return_value.returncode = 1
    with pytest.raises(RuntimeError, match="mount"):
        Colab("adc").mount("one")


def test_native_mount_requires_success_marker_and_no_kernel_error(monkeypatch):
    state = SimpleNamespace()
    outputs = [{"text": "MESOZOIC_DRIVE_READY\n"}]

    def automation(name, op, code, **kwargs):
        assert name == "one" and op == "drivemount" and kwargs["allow_stdin"]
        assert "drive.mount(" in code and "os.path.ismount(" in code
        state._history.log_event(name, "drive_auth_needed", {"uri": "private"})
        state._history.log_event(name, "automation_result", {"outputs": outputs})
        assert "private" not in repr(vars(state._history))

    monkeypatch.setitem(sys.modules, "colab_cli.auth", SimpleNamespace(AuthProvider=str))
    monkeypatch.setitem(sys.modules, "colab_cli.common", SimpleNamespace(state=state))
    monkeypatch.setitem(sys.modules, "colab_cli.commands.automation", SimpleNamespace(run_automation=automation))
    transport._helper("adc", "one")
    outputs.append({"output_type": "error"})
    with pytest.raises(SystemExit):
        transport._helper("adc", "one")
    outputs.clear()
    with pytest.raises(SystemExit):
        transport._helper("adc", "one")


def test_submit_one_detached_script_with_exclusive_private_log(tmp_path, monkeypatch):
    start = Mock()
    monkeypatch.setattr(subprocess, "Popen", start)
    script = tmp_path / "run.py"
    script.write_text("print(42)")
    log = tmp_path / "run.log"
    cli = Colab("oauth2")
    cli.submit("one", script, log)
    with pytest.raises(FileExistsError):
        cli.submit("one", script, log)
    start.assert_called_once()
    args, opts = start.call_args
    assert Path(args[0][2]).name == "client.py" and args[0][3] == str(log)
    assert args[0][4:8] == [sys.executable, "-I", "-m", "colab_cli.cli"]
    assert args[0][8:] == ["--auth", "oauth2", "exec", "-s", "one", "--timeout", "0", "-f", str(script)]
    assert opts["start_new_session"] and opts["stdin"] == subprocess.DEVNULL
    assert stat.S_IMODE(log.stat().st_mode) == 0o600


def test_progress_reads_are_file_downloads_only(commands):
    path = "/content/mesozoic-status.json"
    data = b'{"event": "training"}'

    def download(cmd, **kwargs):
        assert cmd[6:-1] == ["download", "-s", "one", path]
        Path(cmd[-1]).write_bytes(data)
        return subprocess.CompletedProcess(cmd, 0)

    commands.side_effect = download
    cli = Colab("adc")
    assert cli.read_json("one", path) == {"event": "training"}
    data = b'{"event":'
    assert cli.read_json("one", path) is None
    with pytest.raises(ValueError):
        cli.read_json("one", "/content/../etc/private.json")
    assert commands.call_count == 2


def test_stop_requires_a_specific_session(commands):
    cli = Colab("adc")
    for bad in ("", "--all", "../other"):
        with pytest.raises(ValueError):
            cli.stop(bad)
    cli.stop("one")
    commands.assert_called_once()
    assert commands.call_args.args[0][-3:] == ["stop", "-s", "one"]
