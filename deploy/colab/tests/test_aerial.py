"""Exercise the Google Colab launcher without allocating a VM or accessing Drive."""

import ast
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deploy.colab import plan
from environments.shared.motion.aerial_config import BEHAVIORS

SPECIES = "quetzalcoatlus_northropi"
REVISION = "d" * 40
NOTEBOOK = (plan.ROOT / plan.NOTEBOOK).read_text()


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_aerial_form_pins_revision_drive_and_parent(behavior):
    parent = "" if behavior == "hold" else "trusted-parent"
    campaign = plan.Campaign([SPECIES], [42], behavior=behavior, total_timesteps=1600, trunk_from=parent)
    (job,) = campaign.jobs(REVISION)
    script = job.script(NOTEBOOK)
    cells = dict(ast.literal_eval(ast.parse(script).body[-1].value.args[0]))
    assert f"REPO_REF = {REVISION!r}" in cells["setup"]
    form = {}
    for tag in ("settings", "identity", "training-options"):
        exec(cells[tag], form)
    assert (form["BEHAVIOR"], form["SEED"], form["TOTAL_TIMESTEPS"]) == (behavior, 42, "1600")
    assert form["USE_GOOGLE_DRIVE"] and form["AUTO_DISCONNECT"]
    assert (form["MODE"], form["RUN_KIND"], form["TRUNK_FROM"]) == ("train", "screen", parent)
    with pytest.raises(ValueError, match="final policy"):
        job.script(NOTEBOOK, attempt=2)


@pytest.mark.parametrize(
    "overrides",
    [
        {"behavior": "launch"},
        {"algorithm": "sac"},
        {"seeds": [2**32]},
        {"total_timesteps": 801},
        {"trunk_from": "parent"},
        {"behavior": "recover", "trunk_from": "../parent"},
        {"behavior": "recover", "trunk_from": f"sb3-{SPECIES}-anatomical-recover-s0"},
    ],
)
def test_bad_aerial_campaign(overrides):
    with pytest.raises(ValueError):
        plan.Campaign(**({"species": [SPECIES], "seeds": [0], "behavior": "hold"} | overrides)).jobs(REVISION)


def test_aerial_kernel_saves_and_verifies_a_real_pilot_before_release(tmp_path, monkeypatch):
    from environments.shared.sb3_runtime import configure_tensorboard

    configure_tensorboard()
    pytest.importorskip("stable_baselines3")
    from environments.shared import notebook_runtime
    from notebook_support.sb3 import session

    content = tmp_path / "content"
    root = content / "drive/MyDrive/mesozoic-labs"
    root.mkdir(parents=True)
    drive, runtime = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive, runtime=runtime))
    monkeypatch.setattr(os.path, "ismount", lambda path: path == content / "drive")
    monkeypatch.setattr(notebook_runtime, "time", Mock())
    monkeypatch.setattr(session, "_kernel", session.Runtime())

    def logs(repo_root, *, in_colab, use_drive):
        assert in_colab and use_drive
        drive.mount(str(content / "drive"))
        return root / "logs"

    monkeypatch.setattr(session, "log_directory", logs)

    # Replace just the checkout and installation. Execute the training and verification cells intact.
    notebook = json.loads(NOTEBOOK)
    setup = next(cell for cell in notebook["cells"] if cell["metadata"]["id"] == "setup")
    setup["source"] = [
        'REPO_REF = "main"  # @param\n',
        "IN_COLAB=True\nrequested_commit=REPO_REF\n",
        f"from pathlib import Path\nrepo_root=Path({str(plan.ROOT)!r})\n",
    ]
    (job,) = plan.Campaign([SPECIES], [0], behavior="hold").jobs(REVISION)
    script = job.script(json.dumps(notebook)).replace("/content/", str(content) + "/")
    receipt = root / "colab-runs" / job.run_id / "1.json"

    def flush():
        row = json.loads(receipt.read_text())
        assert row["event"] == "verified" and row["steps"] == 800
        directory = root / "logs" / SPECIES / "anatomical/ppo_screen" / job.run_id
        assert row["path"] == str(directory)
        assert json.loads((directory / "evaluation.json").read_text())["run"]["behavior"] == "hold"

    drive.flush_and_unmount.side_effect = flush
    exec(script, {})
    drive.mount.assert_not_called()
    drive.flush_and_unmount.assert_called_once()
    runtime.unassign.assert_called_once()
    with pytest.raises(RuntimeError, match="FileExistsError"):
        exec(script, {})
    assert json.loads(receipt.read_text())["event"] == "verified"
    runtime.unassign.assert_called_once()
