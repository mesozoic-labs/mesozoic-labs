"""Exercise the experimental notebook without Colab, a network or the training extra."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from environments.shared.motion.aerial import BEHAVIORS, Task
from environments.shared.motion.flight_evaluation import evaluate

from .notebook_cells import REPO_ROOT, code_cell_sources

NOTEBOOK = REPO_ROOT / "notebooks" / "aerial_training.ipynb"
SETUP, FORM, STORAGE, RUN, SCORES, CHART, VERIFY, DOWNLOAD, FINISH = code_cell_sources(NOTEBOOK)


def test_colab_installs_training_extra_with_example_sources(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    commands = Mock()
    monkeypatch.setattr(subprocess, "run", commands)
    commit = "a" * 40
    git = Mock(side_effect=["", "", "", "", commit, "", commit, ""])
    monkeypatch.setattr(subprocess, "check_output", git)
    code = SETUP.replace("/content/mesozoic-labs-aerial", str(checkout)).replace(
        'REPO_REF = "main"', f'REPO_REF = "{commit}"'
    )
    scope = {}
    exec(code, scope)
    assert scope["requested_commit"] == commit
    calls = [call.args[0] for call in git.call_args_list]
    assert any("environments" in args and "notebook_support" in args for args in calls)
    assert ["git", "checkout", "--detach", commit] in calls
    assert any(args[1] == "fetch" and args[-1] == commit for args in calls)
    commands.assert_called_once_with(
        [sys.executable, checkout / "notebook_support/colab/install.py", "--extras", "train"], check=True
    )
    git.side_effect = ["", commit, "b" * 40]
    with pytest.raises(RuntimeError, match="restart"):
        exec(code, scope)
    assert commands.call_count == 1


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.chdir(NOTEBOOK.parent)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    ns = {}
    exec(SETUP, ns)
    exec(FORM, ns)
    exec(STORAGE, ns)
    assert ns["runs"] == REPO_ROOT / "logs/quetzalcoatlus_northropi/anatomical/ppo_screen"
    ns.update(train=Mock(), evaluate_run=Mock(), verify_run=Mock(), runs=tmp_path)
    return ns


def test_form_offers_every_behavior_and_passes_parent_folder(session, tmp_path):
    choices = next(line for line in FORM.splitlines() if line.startswith("BEHAVIOR ="))
    assert json.loads(choices.split("@param")[1]) == list(BEHAVIORS)
    assert session["BEHAVIOR"] == "hold"
    previous = None
    for behavior in BEHAVIORS:
        session.update(BEHAVIOR=behavior, PARENT_DIR=previous.name if previous else "")
        exec(RUN, session)
        directory = session["directory"]
        assert directory.parent == tmp_path and directory != previous
        task = Task("quetzalcoatlus_northropi", behavior)
        session["train"].assert_called_with(task, directory, steps=800, seed=0, warm_start=previous)
        previous = directory
    session["evaluate_run"].assert_not_called()


def test_evaluation_uses_saved_behavior_for_scores_and_chart(session, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    session["MODE"] = "evaluate"
    with pytest.raises(ValueError, match="RUN_DIR"):
        exec(RUN, session)
    session["RUN_DIR"] = "saved"
    task = Task("quetzalcoatlus_northropi", "follow_direction")
    trials = evaluate(task, lambda obs: np.zeros(2, dtype=np.float32))
    run = dict(species=task.species, behavior=task.behavior, seed=0, steps=800)
    session["evaluate_run"].return_value = dict(run=run, policy=trials, scripted=trials)
    monkeypatch.setattr(plt, "show", lambda: None)
    for cell in (RUN, SCORES, CHART, VERIFY, DOWNLOAD, FINISH):
        exec(cell, session)
    plt.close(session["fig"])
    session["train"].assert_not_called()
    session["evaluate_run"].assert_called_once_with(tmp_path / "saved")
    assert "course" in session["axes"][0].get_title().lower()


def test_colab_requires_real_mount_and_keeps_drive_runs_under_aerial(session, monkeypatch, tmp_path):
    mount = tmp_path / "drive"
    (mount / "MyDrive").mkdir(parents=True)
    drive = SimpleNamespace(mount=Mock())
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive))
    session.update(IN_COLAB=True, USE_GOOGLE_DRIVE=True, AUTO_DISCONNECT=True, RUN_DIR="hold")
    storage = STORAGE.replace("/content/drive", str(mount))
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    with pytest.raises(RuntimeError, match="mount"):
        exec(storage, session)
    session["train"].assert_not_called()
    monkeypatch.setattr(os.path, "ismount", lambda path: path == mount)
    exec(storage, session)
    exec(RUN, session)
    assert (
        session["directory"] == mount / "MyDrive/mesozoic-labs/logs/quetzalcoatlus_northropi/anatomical/ppo_screen/hold"
    )
    session["RUN_DIR"] = "../escape"
    with pytest.raises(ValueError, match="Drive"):
        exec(RUN, session)
    session["train"].assert_called_once()
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    with pytest.raises(RuntimeError, match="Drive"):
        exec(VERIFY, session)
    assert session["verified"] is False


def test_verified_drive_training_can_disconnect_but_local_runs_stay(session, monkeypatch):
    from environments.shared import notebook_runtime

    disconnect = Mock()
    monkeypatch.setattr(notebook_runtime, "disconnect_runtime", disconnect)
    monkeypatch.setattr(os.path, "ismount", lambda _: True)
    session.update(IN_COLAB=True, AUTO_DISCONNECT=True, on_drive=True)
    exec(RUN, session)
    exec(FINISH, session)
    disconnect.assert_not_called()
    exec(VERIFY, session)
    exec(FINISH, session)
    assert disconnect.call_args.kwargs["flush_drive"] is True
    session["on_drive"] = False
    exec(RUN, session)
    exec(VERIFY, session)
    exec(FINISH, session)
    assert disconnect.call_args.kwargs["flush_drive"] is False
    session["on_drive"] = True
    exec(RUN, session)
    exec(VERIFY, session)
    exec(FINISH, session)
    assert disconnect.call_args.kwargs["flush_drive"] is False
    session["verify_run"].side_effect = ValueError("damaged")
    with pytest.raises(ValueError, match="damaged"):
        exec(VERIFY, session)
    assert session["verified"] is False
