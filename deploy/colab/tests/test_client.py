"""Exercise client supervision offline with local dummy commands only."""

import json
import os
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from deploy.colab import client


def test_private_detached_log_and_exit_evidence(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    supervisors = []

    def launch(*args, **kwargs):
        supervisors.append(real_popen(*args, **kwargs))
        return supervisors[-1]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", launch)
    log = tmp_path / "seed-1.log"
    script = tmp_path / "fake.py"
    script.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "print(os.environ['TEST_OUTPUT'], flush=True)\n"
        "print('private stderr', file=sys.stderr)\n"
        "for _ in range(500):\n"
        "    if Path('finish').exists(): break\n"
        "    time.sleep(0.01)\n"
        "sys.exit(9)\n"
    )
    cmd = [sys.executable, "-I", "fake.py", "private argument"]
    client.start_client(cmd, log, {**os.environ, "TEST_OUTPUT": "notebook stdout"})
    try:
        for _ in range(300):
            if client.client_status(log)["state"] == "running" and log.read_text():
                break
            time.sleep(0.01)
        assert client.client_status(log)["state"] == "running"
        with pytest.raises(FileExistsError):
            client.start_client(cmd, log, {})
    finally:
        (tmp_path / "finish").touch()
        supervisors[0].wait(timeout=10)
    assert len(supervisors) == 1
    assert log.read_text() == "notebook stdout\n"
    evidence = tmp_path / "seed-1.log.client"
    assert stat.S_IMODE(evidence.stat().st_mode) == 0o600
    assert "private" not in evidence.read_text()
    result = client.client_status(log)
    assert result == {"state": "exited", "exit_code": 9, "utc": result["utc"]}
    assert datetime.fromisoformat(result["utc"]).tzinfo == timezone.utc


def test_no_duplicate_execution_on_wait_timeout_or_write_failure(tmp_path, monkeypatch):
    process = Mock()
    process.wait.side_effect = [subprocess.TimeoutExpired([], 30), 0]
    launch = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", launch)
    record = Mock(side_effect=[OSError(), None, None])
    monkeypatch.setattr(client, "_record", record)
    log = tmp_path / "seed.log"
    client._supervise(log, ["dummy"])
    launch.assert_called_once_with(["dummy"])
    assert [call.args for call in record.call_args_list] == [(log, "running"), (log, "running"), (log, "exited", 0)]


def test_spawn_failure_omits_private_details(tmp_path, monkeypatch):
    log = tmp_path / "seed.log"
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=OSError("private error")))
    client._supervise(log, ["private command"])
    assert client.client_status(log)["state"] == "launch_failed"
    assert "private" not in (tmp_path / "seed.log.client").read_text()


def test_stale_client_does_not_rely_on_pid_or_log_timestamp(tmp_path):
    log = tmp_path / "seed.log"
    log.touch()
    evidence = tmp_path / "seed.log.client"
    stamp = (datetime.now(timezone.utc) - timedelta(minutes=3)).isoformat()
    evidence.write_text(json.dumps({"state": "running", "utc": stamp, "pid": os.getpid(), "secret": "private"}))
    assert client.client_status(log) == {"state": "stale", "utc": stamp}
    evidence.write_text(json.dumps({"state": "exited", "utc": stamp, "exit_code": 0}))
    assert client.client_status(log) == {"state": "exited", "utc": stamp, "exit_code": 0}


def test_missing_or_invalid_evidence_discloses_nothing(tmp_path):
    log = tmp_path / "seed.log"
    evidence = tmp_path / "seed.log.client"
    assert client.client_status(log) == {"state": "unknown"}
    for value in (
        "[]",
        "{",
        '{"state":"running","utc":"2026-01-01"}',
        '{"state":"exited","utc":"2026-01-01T00:00:00Z","exit_code":"private"}',
        '{"state":"private","utc":"2026-01-01T00:00:00Z"}',
    ):
        evidence.write_text(value)
        assert client.client_status(log) == {"state": "unknown"}
