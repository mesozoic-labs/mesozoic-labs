"""Drive and training doubles keep these full-notebook tests offline."""

import ast
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deploy.colab.notebook import build_script
from environments.shared.model_id import ModelId
from environments.shared.result_bundle import record_trunk_run
from environments.shared.run_tree import run_tree_name
from notebook_support import sb3
from notebook_support.sb3 import experiment, session

NOTEBOOK = (Path(__file__).resolve().parents[3] / "notebooks/sb3_training.ipynb").read_text()
REVISION = "d" * 40
LAND = {"SPECIES": "velociraptor_mongoliensis", "SEED": 43}
MARINE = {"SPECIES": "keuppia_levante", "SEED": 43, "TOTAL_TIMESTEPS": "100000"}


def test_compile_pinned_notebook():
    script = build_script(NOTEBOOK, REVISION, LAND, "run", 1)
    compile(script, "<colab>", "exec")
    cells = ast.literal_eval(ast.parse(script).body[-1].value.args[0])
    original = [c for c in json.loads(NOTEBOOK)["cells"] if c["cell_type"] == "code"]
    for (tag, code), cell in zip(cells, original, strict=True):
        assert tag == cell["metadata"]["id"]
        if tag == "setup":
            assert f"REPO_REF = {REVISION!r}" in code
        elif tag != "settings":
            assert code == "".join(cell["source"])


@pytest.mark.parametrize("fields", [{"MODE": "resume"}, {"SEED": True}, {"ADVANCED": {}}, {"AUTO_DISCONNECT": False}])
def test_reject_unsafe_form(fields):
    with pytest.raises(ValueError):
        build_script(NOTEBOOK, REVISION, LAND | fields, "run", 1)


def test_reject_incompatible_notebook():
    with pytest.raises(ValueError, match="Incompatible"):
        build_script(NOTEBOOK.replace('"id": "verify"', '"id": "lost"'), REVISION, LAND, "run", 1)


@pytest.fixture
def vm(tmp_path, monkeypatch):
    # Only replace environment provisioning. Run the real notebook cells from
    # settings through finish, with an instrumented session in place of SB3.
    notebook = json.loads(NOTEBOOK)
    setup = next(c for c in notebook["cells"] if c["metadata"]["id"] == "setup")
    setup["source"] = ['REPO_REF = "main"  # @param\n', "IN_COLAB=True\nrequested_commit=REPO_REF\nrepo_root=None\n"]
    content = tmp_path / "content"
    root = content / "drive/MyDrive/mesozoic-labs"
    root.mkdir(parents=True)
    drive = Mock()
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive))
    monkeypatch.setattr(os.path, "ismount", lambda path: path == content / "drive")
    monkeypatch.setattr(sb3, "curriculum", SimpleNamespace(halt=Mock()), raising=False)
    recipe = dict(
        algorithm="ppo",
        n_envs=4,
        seed=43,
        source="recipe",
        rollout_steps=0,
        hyperparameters={},
        environment={},
        evaluation={},
    )
    monkeypatch.setattr(experiment, "stage_settings", lambda *_: recipe)
    trainer = Mock()
    monkeypatch.setattr(session, "TrainingSession", lambda *args, **kwargs: trainer)

    def configure(_, **kwargs):
        trainer.config = session.TrainingConfig.from_form(**kwargs)
        trainer.action = trainer.config.mode
        trainer.model_id = ModelId(trainer.config.species, trainer.config.embodiment)

    def open_run():
        drive.mount(str(content / "drive"))
        c = trainer.config
        if not c.run_id:
            result = trainer.swimmer_output
        else:
            tree = run_tree_name(c.algorithm, run_kind=c.run_kind)
            result = trainer.model_id.path(root / "logs") / tree / c.run_id
        result.mkdir(parents=True, exist_ok=c.mode == "resume")
        if c.run_id and c.mode == "train":
            record_trunk_run(result, trunk_dir=None, log_dir=result.parent)
            (result / "provenance.json").write_text(
                json.dumps(
                    dict(
                        run_id=c.run_id,
                        training_seed=c.seed,
                        species=c.species,
                        embodiment=c.embodiment,
                        algorithm=c.algorithm.upper(),
                        run_kind=c.run_kind,
                        repository_commit=REVISION,
                    )
                )
            )
        trainer.run_dir = result
        return result

    def train(stage):
        trainer.prepare.call_args.kwargs["on_progress"](
            stage.id, dict(steps=80, target=100, unit="timesteps", state="training")
        )
        return dict(decision="train", checkpoint=None, normalization=None, metrics={})

    trainer.configure_form.side_effect = configure
    trainer.open_run.side_effect = open_run
    trainer.resolve.return_value = (session.Stage("hold", None, 100, "timesteps", None),)
    trainer.checkpoint_sources.return_value = {}
    trainer.preflight.return_value = trainer.baseline.return_value = trainer.resume.return_value = None
    trainer.run_stage.side_effect = train
    trainer.evaluate.return_value = None
    trainer.plots.return_value = trainer.replays.return_value = ()

    def run(form, attempt=1):
        script = build_script(json.dumps(notebook), REVISION, form, "run", attempt)
        exec(script.replace("/content/", str(content) + "/"), {})

    def interrupt(form):
        # Simulate loss of the VM mid-rollout. No subsequent failure or
        # completion notification reaches the last durable Drive receipt.
        with monkeypatch.context() as disconnected:

            def lose_vm(stage):
                train(stage)
                disconnected.setattr(os.path, "ismount", lambda path: False)
                raise ConnectionError("runtime lost")

            disconnected.setattr(trainer.run_stage, "side_effect", lose_vm)
            with pytest.raises(RuntimeError, match="ConnectionError"):
                run(form)
        assert json.loads((root / "colab-runs/run/1.json").read_text())["event"] == "training"
        return trainer.run_dir

    return SimpleNamespace(
        run=run,
        interrupt=interrupt,
        trainer=trainer,
        drive=drive,
        content=content,
        receipts=root / "colab-runs/run",
        local=content / "mesozoic-status.json",
    )


def test_run_all(vm):
    vm.run(LAND | {"RUN_KIND": "quick_test", "RUN_LABEL": "'\nraise SystemExit()"})
    vm.drive.mount.assert_not_called()
    calls = [call[0] for call in vm.trainer.method_calls]
    assert calls == [
        "configure_form",
        "open_run",
        "resolve",
        "checkpoint_sources",
        "preflight",
        "baseline",
        "prepare",
        "run_stage",
        "evaluate",
        "plots",
        "replays",
        "verify",
        "finish",
    ]
    assert vm.trainer.config.auto_disconnect and vm.trainer.config.use_google_drive
    assert not vm.trainer.display_inline
    status = json.loads(vm.local.read_text())
    assert status == json.loads((vm.receipts / "1.json").read_text())
    assert status["event"] == "verified" and status["steps"] == 80
    assert status["path"].endswith("/ppo_quick_test/run")
    with pytest.raises(RuntimeError, match="FileExistsError"):
        vm.run(LAND)
    with pytest.raises(RuntimeError, match="ValueError"):
        vm.run(LAND | {"MODE": "resume", "RUN_KIND": "quick_test", "RUN_LABEL": "'\nraise SystemExit()"}, 2)
    vm.trainer.finish.assert_called_once()


def test_halt_before_runtime_release(vm, monkeypatch):
    def halt():
        assert json.loads((vm.receipts / "1.json").read_text())["error"] == "CurriculumHalt"
        monkeypatch.setattr(os.path, "ismount", lambda path: False)
        raise RuntimeError("gate failure")

    sb3.curriculum.halt.side_effect = halt
    vm.trainer.run_stage.side_effect = lambda _: sb3.curriculum.halt()
    with pytest.raises(RuntimeError, match="RuntimeError"):
        vm.run(LAND)
    vm.trainer.evaluate.assert_not_called()
    vm.trainer.finish.assert_not_called()
    assert json.loads((vm.receipts / "1.json").read_text())["event"] == "failed"


@pytest.mark.parametrize("failure", ["verify", "finish"])
def test_failure_does_not_count_as_success(vm, failure, capsys):
    getattr(vm.trainer, failure).side_effect = RuntimeError("sensitive content")
    with pytest.raises(RuntimeError, match="RuntimeError"):
        vm.run(LAND)
    assert json.loads((vm.receipts / "1.json").read_text())["event"] == "failed"
    assert "sensitive content" not in capsys.readouterr().out
    if failure == "verify":
        vm.trainer.finish.assert_not_called()


def test_interrupted_land_resume(vm):
    previous = vm.interrupt(LAND)
    old = (vm.receipts / "1.json").read_bytes()
    with pytest.raises(RuntimeError, match="ValueError"):
        vm.run(LAND | {"MODE": "resume", "SEED": 44}, 2)
    vm.trainer.run_stage.side_effect = None
    vm.trainer.run_stage.return_value = dict(decision="resume", metrics={}, checkpoint=None, normalization=None)
    vm.run(LAND | {"MODE": "resume", "STAGE_OVERRIDE": "hold"}, 2)
    vm.trainer.resume.assert_called_once()
    assert vm.trainer.config.trunk_from == ""
    assert vm.trainer.run_dir == previous
    assert (vm.receipts / "1.json").read_bytes() == old
    assert json.loads((vm.receipts / "2.json").read_text())["event"] == "verified"


def test_no_resume_after_explicit_failure(vm):
    vm.trainer.run_stage.side_effect = KeyboardInterrupt()
    with pytest.raises(RuntimeError, match="KeyboardInterrupt"):
        vm.run(LAND)
    with pytest.raises(RuntimeError, match="ValueError"):
        vm.run(LAND | {"MODE": "resume"}, 2)
    assert not (vm.receipts / "2.json").exists()
    vm.trainer.resume.assert_not_called()


@pytest.mark.parametrize("changed", ["provenance.json", "hold/gate_verdict.json", "hold/models/stage1_final.zip"])
def test_resume_rejects_changed_artifacts(vm, changed):
    target = vm.interrupt(LAND) / changed
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}")
    with pytest.raises(RuntimeError, match="ValueError"):
        vm.run(LAND | {"MODE": "resume"}, 2)
    vm.trainer.open_run.assert_called_once()
    vm.trainer.resume.assert_not_called()


def test_swimmer_continues_in_new_directory_with_remaining_budget(vm):
    previous = vm.interrupt(MARINE)
    saved = dict(species="keuppia_levante", behavior="hold", seed=43, initial_decisions=0, requested_decisions=100000)
    relative = "checkpoints/hold-16384.zip"
    progress = dict(latest_checkpoint=relative, target_decisions=100000, total_decisions=20480, state="training")
    (previous / "settings.json").write_text(json.dumps(saved))
    (previous / "progress.json").write_text(json.dumps(progress))
    (previous / "checkpoints").mkdir()
    with zipfile.ZipFile(previous / relative, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": 16384}))
    vm.trainer.run_stage.side_effect = None
    vm.trainer.run_stage.return_value = dict(decision="continue", metrics={}, checkpoint=None, normalization=None)
    vm.run(MARINE | {"MODE": "resume", "CHECKPOINT_PATH": relative}, 2)
    assert vm.trainer.run_dir != previous
    assert vm.trainer.config.checkpoint_path == str(previous / relative)
    assert vm.trainer.config.total_timesteps == 100000 - 16384
    assert json.loads((vm.receipts / "2.json").read_text())["event"] == "verified"
