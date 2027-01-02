"""Experimental aerial PPO runner, including a real rollout with the train extra."""

import json
import shutil
from pathlib import Path

import pytest

from environments.shared import behaviors
from environments.shared.file_io import sha256_file
from environments.shared.motion import train_aerial
from environments.shared.motion.aerial import Task
from environments.shared.policy_loading import load_sb3_model
from environments.shared.sb3_runtime import configure_tensorboard

SPECIES = "quetzalcoatlus_northropi"
HOLD = Task(SPECIES, "hold")
RECOVER = Task(SPECIES, "recover")


@pytest.mark.parametrize("steps,seed", [(0, 0), (-800, 0), (801, 0), (800, -1), (800, 2**32), (800, True)])
def test_reject_bad_budget_before_training(tmp_path, steps, seed):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="steps|seed"):
        train_aerial.train(HOLD, output, steps, seed)
    assert not output.exists()


def test_refuse_existing_directory_or_invalid_parent(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(FileExistsError):
        train_aerial.train(HOLD, tmp_path, 800, 0)
    with pytest.raises(ValueError, match="no warm-start parent"):
        train_aerial.train(HOLD, output, 800, 0, warm_start=tmp_path)
    with pytest.raises(ValueError, match="Expected an aerial PPO run"):
        train_aerial.train(RECOVER, output, 800, 0, warm_start=tmp_path)
    assert not output.exists()


def test_cli_rejects_mixed_modes_and_defaults_to_one_rollout(tmp_path, monkeypatch, capsys):
    def train(task, directory, steps, seed, warm_start):
        assert task == Task(SPECIES, "follow_direction")
        assert directory == tmp_path / "run"
        assert (steps, seed, warm_start) == (800, 0, None)
        return {"ok": True}

    monkeypatch.setattr(train_aerial, "train", train)
    train_aerial.main([SPECIES, "--behavior", "follow_direction", "--output", str(tmp_path / "run")])
    assert json.loads(capsys.readouterr().out) == {"ok": True}
    with pytest.raises(SystemExit, match="2"):
        train_aerial.main(["--evaluate", str(tmp_path), "--steps", "800"])


@pytest.fixture(scope="module")
def hold_run(tmp_path_factory):
    configure_tensorboard()
    pytest.importorskip("stable_baselines3")
    path = tmp_path_factory.mktemp("aerial") / "hold"
    return path, train_aerial.train(HOLD, path, steps=800, seed=0)


def test_replay_scores_frozen_policy_and_fixed_glide(hold_run, capsys):
    path, report = hold_run
    metadata = report["run"]
    assert metadata == json.loads((path / "run.json").read_text())
    assert metadata["warm_start"] is None
    assert metadata["steps"] == 800 and metadata["seed"] == 0
    assert metadata["contract"][HOLD.model_path.name] == sha256_file(HOLD.model_path)
    assert metadata["contract"]["behaviors.py"] == sha256_file(Path(behaviors.__file__))
    for key in ("policy", "scripted"):
        panel = report[key]
        assert panel["behavior"] == "hold"
        assert panel["summary"]["trials"] == len(panel["episodes"]) > 0
    assert report == json.loads((path / "evaluation.json").read_text())
    before = {f.name: f.stat().st_mtime_ns for f in path.iterdir()}
    train_aerial.main(["--evaluate", str(path)])
    assert json.loads(capsys.readouterr().out) == report
    assert {f.name: f.stat().st_mtime_ns for f in path.iterdir()} == before


def test_changed_behavior_chain_blocks_replay_and_transfer(hold_run, tmp_path, monkeypatch):
    path, _ = hold_run
    changed = tmp_path / "behaviors.py"
    changed.write_text("STANDARD_BEHAVIORS = ('recover', 'hold')")
    monkeypatch.setattr(behaviors, "__file__", str(changed))
    with pytest.raises(ValueError, match="contract has changed"):
        train_aerial.evaluate_run(path)
    with pytest.raises(ValueError, match="contract has changed"):
        train_aerial.validate_parent(path, RECOVER)


def test_warm_start_transfers_weights_and_statistics_to_next_stage(hold_run, tmp_path, monkeypatch):
    import stable_baselines3 as sb3
    import torch

    path, report = hold_run
    source = load_sb3_model(path / "policy.zip", algorithm="ppo", device="cpu")
    learn = sb3.PPO.learn

    def checked_learn(model, **kwargs):
        torch.testing.assert_close(model.policy.state_dict(), source.policy.state_dict(), rtol=0, atol=0)
        assert not model.policy.optimizer.state
        assert model.env.training and model.env.obs_rms.count >= 800
        assert model.seed == 7
        return learn(model, **kwargs)

    monkeypatch.setattr(sb3.PPO, "learn", checked_learn)
    child = train_aerial.train(RECOVER, tmp_path / "recover", 800, 7, warm_start=path)
    assert child["run"]["warm_start"] == {
        "species": SPECIES,
        "behavior": "hold",
        "artifacts": report["run"]["artifacts"],
    }
    assert child["run"]["steps"] == 800 and child["policy"]["behavior"] == "recover"
    with pytest.raises(ValueError, match="immediate parent"):
        train_aerial.train(Task(SPECIES, "locomote"), tmp_path / "skip", 800, 0, warm_start=path)
    assert not (tmp_path / "skip").exists()


@pytest.mark.parametrize("mismatch", ["contract", "policy", "statistics", "relabel", "species", "missing"])
def test_incompatible_runs_fail_before_loading(hold_run, tmp_path, mismatch):
    path = shutil.copytree(hold_run[0], tmp_path / "bad")
    manifest = path / "run.json"
    run = json.loads(manifest.read_text())
    if mismatch == "contract":
        run["contract"]["aerial.py"] = "old"
    elif mismatch == "policy":
        (path / "policy.zip").write_bytes(b"other policy")
    elif mismatch == "statistics":
        (path / "observation.pkl").write_bytes(b"other statistics")
        # Updating a sidecar digest cannot override the pairing in the policy.
        run["artifacts"]["observation.pkl"] = sha256_file(path / "observation.pkl")
    elif mismatch == "relabel":
        run["behavior"] = "recover"
    elif mismatch == "species":
        run["species"] = "other_species"
    else:
        (path / "observation.pkl").unlink()
    manifest.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="contract|statistics|metadata|species|Cannot read"):
        train_aerial.evaluate_run(path)


def test_verify_before_disconnect_checks_saved_report(hold_run, tmp_path):
    path, report = hold_run
    target = shutil.copytree(path, tmp_path / "copy")
    train_aerial.verify_run(target, report, training=True)
    (target / "evaluation.json").write_text("{}")
    with pytest.raises(ValueError, match="saved evaluation"):
        train_aerial.verify_run(target, report, training=True)
    with pytest.raises(ValueError, match="evaluated run"):
        train_aerial.verify_run(target, {"run": {}}, training=False)
