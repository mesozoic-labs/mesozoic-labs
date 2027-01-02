"""Exercise the experimental notebook without Colab, a network or the training extra."""

import json
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from examples.shared.aerial import BEHAVIORS, Task
from examples.shared.flight_evaluation import evaluate

from .notebook_cells import REPO_ROOT, code_cell_sources

NOTEBOOK = REPO_ROOT / "notebooks" / "aerial_training.ipynb"
SETUP, FORM, RUN, SCORES, CHART, DOWNLOAD = code_cell_sources(NOTEBOOK)


def test_colab_installs_training_extra_with_example_sources(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    commands = Mock()
    monkeypatch.setattr(subprocess, "run", commands)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "main\n")
    exec(SETUP.replace("/content/mesozoic-labs-aerial", str(checkout)), {})
    clone, sparse, install = [call.args[0] for call in commands.call_args_list]
    assert clone[:2] == ["git", "clone"] and clone[-1] == checkout
    assert "examples" in sparse and "notebook_support" in sparse
    assert install == [sys.executable, checkout / "notebook_support/colab/install.py", "--extras", "train"]


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.chdir(NOTEBOOK.parent)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("COLAB_GPU", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    ns = {}
    exec(SETUP, ns)
    assert ns["runs"] == REPO_ROOT / "logs/aerial"
    exec(FORM, ns)
    ns.update(train=Mock(), evaluate_run=Mock(), runs=tmp_path)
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
    for cell in (RUN, SCORES, CHART, DOWNLOAD):
        exec(cell, session)
    plt.close(session["fig"])
    session["train"].assert_not_called()
    session["evaluate_run"].assert_called_once_with(tmp_path / "saved")
    assert "course" in session["axes"][0].get_title().lower()
