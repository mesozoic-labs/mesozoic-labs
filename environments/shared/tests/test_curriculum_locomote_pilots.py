"""The short, non-certifying land experiments must use the same training edges as the curriculum."""

import json
import sys
from pathlib import Path

import pytest

from environments.shared.stage_manifest import stage_label


@pytest.fixture
def train_calls(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    calls = []

    def train(species, configs, stage, total_timesteps, **kwargs):
        directory = Path(kwargs["output_dir"])
        calls.append((stage, total_timesteps, directory, kwargs))
        models = directory / "models"
        models.mkdir(parents=True)
        stem = stage_label(stage) + "_final"
        (models / f"{stem}.zip").touch()
        (models / f"{stem}_vecnorm.pkl").touch()

    return train, calls


def _assert_parent(options, directory, stage):
    stem = directory / "models" / f"{stage_label(stage)}_final"
    assert options["load_path"] == f"{stem}.zip"
    assert options["vecnorm_path"] == f"{stem}_vecnorm.pkl"
    assert options["task_load_mode"] == "initialize_next_stage"


def test_velociraptor_mongoliensis_trials_share_the_same_recover_pair(tmp_path, monkeypatch, train_calls):
    from environments.velociraptor_mongoliensis.scripts import compare_progress

    train, calls = train_calls
    monkeypatch.setattr(compare_progress, "train", train)
    monkeypatch.setattr(compare_progress, "_score", lambda *args, **kwargs: [])
    run = tmp_path / "trial"
    compare_progress.run(run, 61)

    assert [(stage, steps, path.name) for stage, steps, path, _ in calls] == [
        (1, 4096, "hold"),
        ("recover", 4096, "recover"),
        (2, 16384, "baseline"),
        (2, 16384, "progress"),
    ]
    _assert_parent(calls[1][3], run / "hold", 1)
    for _, _, directory, options in calls[2:]:
        _assert_parent(options, run / "recover", "recover")
        record = json.loads((directory / "comparison.json").read_text())
        assert record["variant"] == directory.name
        assert record["seed"] == options["seed"] == 61


def test_triceratops_runs_recover_before_locomote(tmp_path, monkeypatch, train_calls):
    from environments.triceratops_horridus.scripts import locomote_pilot

    train, calls = train_calls
    hold = tmp_path / "hold"
    out = tmp_path / "walk"
    monkeypatch.setattr(locomote_pilot.train_base, "train", train)
    monkeypatch.setattr(locomote_pilot, "build_command_tracking_report", lambda *a, **kw: {})
    monkeypatch.setattr(locomote_pilot, "write_command_tracking_report", lambda *a: None)
    monkeypatch.setattr(locomote_pilot, "evaluate_stage_gate", lambda *a, **kw: (True, []))
    monkeypatch.setattr(sys, "argv", ["pilot", "--hold", str(hold), "--out", str(out), "--recover-steps", "4096"])
    assert locomote_pilot.main() == 0

    assert [call[:3] for call in calls] == [("recover", 4096, out / "recover"), (2, 16384, out)]
    _assert_parent(calls[0][3], hold, 1)
    _assert_parent(calls[1][3], out / "recover", "recover")
