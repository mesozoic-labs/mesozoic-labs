"""Run the real Batch command and storage boundary with an offline swimmer trainer."""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from deploy.batch import launch, swimmers, worker
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive
from environments.shared.file_io import sha256_hex
from notebook_support.sb3 import cli, marine_training
from notebook_support.sb3.session import TrainingSession

DEPLOY = launch.Deployment("test-project", "us-central1", "sha256:" + "a" * 64, bucket="test-bucket")


@pytest.mark.parametrize("species", marine_training.SPECIES)
@pytest.mark.parametrize("behavior", marine_training.BEHAVIORS)
@pytest.mark.parametrize("seed", [42, 60, 80])
def test_batch_agrees_with_cli_and_notebook(monkeypatch, tmp_path, species, behavior, seed):
    seen = []
    monkeypatch.setattr(TrainingSession, "run", lambda s: seen.append(s.config))
    monkeypatch.setattr(TrainingSession, "report", Mock())
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)
    monkeypatch.setattr(worker.Bucket, "connect", lambda _: FakeBucket())
    monkeypatch.setenv("GCS_BUCKET", DEPLOY.bucket)
    monkeypatch.delenv("MESO_DRIVE", raising=False)
    monkeypatch.setattr(swimmers, "_verify", Mock())
    monkeypatch.setattr(worker.GCSStorage, "snapshot", Mock())
    monkeypatch.setattr(worker.GCSStorage, "publish", Mock())
    spec = launch.job(DEPLOY, species, seed, "screen", "trial", behavior=behavior)
    monkeypatch.setattr(sys, "argv", launch._commands(spec)[1:])
    worker.main()
    cli.run(species, "anatomical", ["--run-kind", "screen", "--behavior", behavior, "--seed", str(seed)])
    notebook = TrainingSession(tmp_path, in_colab=True)
    notebook.configure_form(
        {}, species=species, embodiment="anatomical", behavior=behavior, seed=seed, run_kind="screen"
    )
    batch, terminal = seen
    assert batch == terminal == replace(notebook.config, use_google_drive=False, auto_disconnect=False)
    assert batch.checkpoint_interval == 16_384
    assert marine_training.timestep_budget(batch) == (11_000_000 if behavior == "hold" else 5120)


def _finish(session, total, *, target=None):
    root, config = session.swimmer_output, session.config
    session.run_dir = root
    session._phase = "complete"
    root.mkdir(parents=True, exist_ok=True)
    if config.total_timesteps:
        policy = root / f"{config.behavior}.zip"
        policy.write_bytes(b"updated")
        progress = dict(state="complete", total_decisions=total, target_decisions=target or total)
        (root / "progress.json").write_text(json.dumps(progress))
    else:
        policy = Path(config.checkpoint_path)
    metadata = dict(
        species=config.species,
        behavior=config.behavior,
        total_decisions=total,
        checkpoint_sha256=sha256_hex(policy),
        seeds=[9001, 8006],
        record_forces=True,
    )
    (root / "screen.json").write_text(json.dumps(metadata))
    (root / "reports").mkdir()
    (root / "reports/summary.json").write_text(json.dumps({**metadata, "selected": None}))
    (root / "reports/summary.md").write_text("No eligible checkpoint")


@pytest.mark.parametrize("backend", [FakeBucket, FakeDrive])
def test_warm_start_and_interrupted_job_use_only_remaining_budget(tmp_path, monkeypatch, backend):
    client = backend()
    species = marine_training.SPECIES[0]
    targets = {"recovery": "backup", f"{species}/anatomical/ppo_screen": "swim"}
    monkeypatch.setattr(worker, "training_logs_root", lambda: root)
    monkeypatch.setattr(worker, "publish_counts", Mock(side_effect=AssertionError))
    args = dict(species=species, seed=42, kind="screen", image="offline")

    def train(session):
        session.open_run()
        config = session.config
        if config.behavior == "hold" and config.total_timesteps:
            return _finish(session, 4096)
        policy = Path(config.checkpoint_path)
        if config.total_timesteps == 0:
            assert policy.read_bytes() == b"updated"
            return _finish(session, 4096)
        if not session.saved:
            assert config.total_timesteps == 2048 and policy.read_bytes() == b"updated"
            file = "checkpoints/recover-4608.zip"
            (session.storage.run / "checkpoints").mkdir(parents=True)
            (session.storage.run / file).write_bytes(b"periodic")
            # The policy is published before its screen. An early poll must not commit it.
            session.observe("recover", dict(latest_checkpoint=file, state="checkpoint", steps=4608, target=6144))
            assert session.saved == 0
            evidence = (session.storage.run / file).with_suffix("")
            (evidence / "evaluation").mkdir(parents=True)
            for ms in (1, 2):
                for phase in ("policy", "zero"):
                    (evidence / "evaluation" / f"{phase}-123-{ms}ms.json").write_text("test")
            (evidence / "screen.json").write_text(
                json.dumps(
                    dict(total_decisions=4608, seeds=[123], checkpoint_sha256=sha256_hex(session.storage.run / file))
                )
            )
            # The latest progress is one rollout past the saved checkpoint.
            session.observe("recover", dict(latest_checkpoint=file, state="training", steps=5120, target=6144))
            raise InterruptedError
        assert session.saved == 512 and config.total_timesteps == 1536 and policy.read_bytes() == b"periodic"
        assert session.swimmer_resume_steps == 512
        assert (session.storage.run / "checkpoints/recover-4608/screen.json").exists()
        _finish(session, 6144)

    monkeypatch.setattr(worker.WorkerSession, "run", train)
    root = tmp_path / "first"
    worker.run(client, targets, **args, run_id="parent", swimmer_options={"total_timesteps": 4096})
    source = {"checkpoint_path": "parent/hold.zip"}
    worker.run(client, targets, **args, run_id="evaluate", swimmer_options={**source, "total_timesteps": 0})
    args.update(
        run_id="trial", behavior="recover", swimmer_options={**source, "total_timesteps": 2048, "checkpoint_every": 512}
    )
    with pytest.raises(InterruptedError):
        worker.run(client, targets, **args)
    root = tmp_path / "replacement"
    with pytest.raises(RuntimeError, match="original"):
        worker.run(client, targets, **{**args, "seed": 60}, resume=True)
    worker.run(client, targets, **args, resume=True)
    run = root / f"{species}/anatomical/ppo_screen/trial"
    batch = json.loads((run / "batch.json").read_text())
    assert batch["resumed_after"] == 512 and batch["initial_decisions"] == 4096
    assert batch["resumptions"] == [
        {"after": 512, "parent_checkpoint_sha256": sha256_hex(run / "checkpoints/recover-4608.zip")}
    ]
    assert (run / "recover.zip").read_bytes() == b"updated"
    assert "Resumed after 512 of 2,048" in (run / "reports/summary.md").read_text()
    if backend is FakeBucket:
        assert list(client.data)[-1].endswith("ppo_screen/trial/reports/summary.json")
    else:
        assert client.child("swim", "trial")


def test_missing_final_policy_blocks_publication(tmp_path, monkeypatch):
    client = FakeBucket()
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)

    def train(session):
        session.open_run()
        _finish(session, 512)
        (session.storage.run / "hold.zip").write_bytes(b"changed")

    monkeypatch.setattr(worker.WorkerSession, "run", train)
    with pytest.raises(ValueError, match="mismatched final"):
        worker.run(
            client,
            None,
            species=marine_training.SPECIES[0],
            seed=42,
            kind="screen",
            image="offline",
            run_id="trial",
            swimmer_options={"total_timesteps": 512},
        )
    assert not client.data


def test_final_snapshot_counts_completed_rollout_without_parent_steps(tmp_path, monkeypatch):
    client = FakeBucket()
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)

    def train(session):
        session.open_run()
        _finish(session, 512, target=500)

    monkeypatch.setattr(worker.WorkerSession, "run", train)
    worker.run(
        client,
        None,
        species=marine_training.SPECIES[0],
        seed=42,
        kind="screen",
        image="offline",
        run_id="trial",
        swimmer_options={"total_timesteps": 500},
    )
    assert client.list("mesozoic-labs/recovery/")[0]["name"].endswith("-512.zip")


@pytest.mark.parametrize("species", marine_training.SPECIES)
def test_native_report_after_interruption_keeps_prior_screens(tmp_path, monkeypatch, species):
    """Tiny offline PPO and early faults exercise the real screen, restore and report path."""
    import stable_baselines3 as sb3

    from environments.nanaimoteuthis_haggarti.anatomical import evaluate_hold, report_plot
    from environments.shared.motion import swim_report, train_marine

    class TinyRollout(sb3.PPO):
        def __init__(self, *args, **kwargs):
            if kwargs.get("_init_setup_model", True):
                kwargs.update(n_steps=4, batch_size=4, n_epochs=1)
            super().__init__(*args, **kwargs)

    task = train_marine.Task(species)
    env_type = train_marine.FinHoldEnv if task.fin_hold else train_marine.SwimmingEnv
    original_step = env_type.step

    def early_fault(env, action):
        if env.steps == 1:
            env.data.warning.number[0] = 1
        return original_step(env, action)

    monkeypatch.setattr(sb3, "PPO", TinyRollout)
    monkeypatch.setattr(env_type, "step", early_fault)
    monkeypatch.setattr(evaluate_hold, "plot_motion", lambda *args: None)
    monkeypatch.setattr(report_plot, "plot_report", lambda *args: None)
    for plot in ("_overview", "_motion", "plot_learning"):
        monkeypatch.setattr(swim_report, plot, lambda *args, **kwargs: None)
    bucket = FakeBucket()
    tree = marine_training.run_tree(species, "hold")
    identity = dict(tree=str(tree), seed=42, interval=5, budget=23)
    first = worker.GCSStorage(bucket, tmp_path / "first" / "trial", identity, marker=swimmers.SUMMARY)
    first.open(False)
    args = [species, "--checkpoint-every", "5", "--eval-seeds", "9001"]

    def interrupt(self, root, *, intermediate=None, **_):
        if intermediate and intermediate.name == "hold-12":
            row = dict(state="checkpoint", latest_checkpoint="checkpoints/hold-12.zip", steps=12, target=23)
            assert swimmers.periodic(first, "hold", row, 0) == 12
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(train_marine.Task, "report", interrupt)
        with pytest.raises(InterruptedError):
            train_marine.main([*args, "--output", str(first.run), "--timesteps", "23"])

    restored = worker.GCSStorage(bucket, tmp_path / "second" / "trial", identity, marker=swimmers.SUMMARY)
    restored.open(True)
    saved, sealed = restored.restore()
    assert saved == 12 and not sealed
    config = worker.screen_config(
        species, 42, "hold", {"total_timesteps": 23, "checkpoint_every": 5, "eval_seeds": "9001"}
    )
    settings = swimmers._continue(restored, config, saved)
    monkeypatch.setattr(
        marine_training, "run_swimming", lambda _, output, args: train_marine.main([*args, "--output", str(output)])
    )
    marine_training.train(
        worker.REPOSITORY_ROOT, tmp_path, settings, output=restored.run, in_colab=False, resume_steps=saved
    )
    assert swimmers._verify(restored.run, config, 23) == 24
    with (restored.run / "reports/checkpoints.csv").open() as f:
        assert [int(row["total_decisions"]) for row in csv.DictReader(f)] == [8, 12, 16, 20, 24]
