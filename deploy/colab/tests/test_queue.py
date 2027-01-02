"""Offline integration tests for admission, restart safety and the three commands."""

import json
from unittest.mock import Mock

import pytest

from deploy.colab import cli, launch, queue, resume, status
from deploy.colab.plan import NOTEBOOK, ROOT, Campaign
from deploy.colab.queue import Limits, Store, observe
from deploy.colab.transport import Colab, Inventory, Slot

SPECIES = "velociraptor_mongoliensis"
REVISION = "d" * 40
SOURCE = REVISION, (ROOT / NOTEBOOK).read_text()
OTHER = Slot(None, "T4", "unrelated")


class Fake:
    auth = "oauth2"

    def __init__(self):
        self.slots = []
        self.balance = 500
        self.requests = []
        self.mount = Mock()
        self.stop = Mock(side_effect=self.release)
        self.read_json = Mock(return_value=None)
        self.refuse = set()
        self.logs = []

    def inventory(self):
        return Inventory(self.balance, 1, self.slots.copy())

    def allocate(self, name, hardware):
        self.requests.append(hardware)
        if hardware in self.refuse:
            return False
        self.slots.append(Slot(name, hardware, "endpoint-" + name))
        return True

    def release(self, name):
        self.slots = [s for s in self.slots if s.name != name]

    def submit(self, name, script, log):
        assert self.slots[-1].name == name
        assert "MESOZOIC_STATUS" in script.read_text()
        run_id, number = script.stem.rsplit("-", 1)
        row = event(run_id, int(number), "training")
        log.write_text("MESOZOIC_STATUS " + json.dumps(row) + "\n")
        self.logs.append(log)


def event(run_id, number, phase):
    return dict(
        run_id=run_id, revision=REVISION, attempt=number, event=phase, state="training", utc="2026-01-02T10:20:01+00:00"
    )


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    client = Fake()
    store = Store(tmp_path / "queue")
    monkeypatch.setattr(launch, "source", lambda: SOURCE)
    monkeypatch.setattr(resume, "source", lambda revision: SOURCE)
    monkeypatch.setattr(
        cli, "context", lambda args: (store, client, Limits(tuple(args.hardware), args.max_sessions, args.min_units))
    )
    monkeypatch.setattr(status, "Colab", lambda _: client)
    return store, client


def campaign(seeds=(42,)):
    return ["--species", SPECIES, "--seeds", *map(str, seeds), "--submit"]


def test_clean_only_campaign(ctx, capsys):
    launch.main(["--species", SPECIES, "--seeds", "42", "--no-replay-dashboard"])
    (job,) = json.loads(capsys.readouterr().out)["jobs"]
    assert job["settings"]["REPLAY_DASHBOARD"] is False


def test_named_aerial_pilot_uses_cpu_and_canonical_run_id(ctx):
    store, client = ctx
    launch.main(["--species", "quetzalcoatlus_northropi", "--behavior", "hold", "--seeds", "0", "--submit"])
    assert client.requests == ["CPU"]
    run = store.load("sb3-quetzalcoatlus_northropi-anatomical-hold-s0")
    settings = run["job"]["settings"]
    assert settings["TOTAL_TIMESTEPS"] == "800" and settings["RUN_KIND"] == "screen"
    assert settings["TRUNK_FROM"] == ""


def test_offline_all_species(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch, "source", lambda: SOURCE)
    monkeypatch.setattr(Colab, "inventory", Mock(side_effect=AssertionError("Accessed Colab")))
    state = tmp_path / "preview"
    launch.main(["--state-dir", str(state), "--manifest", str(ROOT / "deploy/colab/hold.toml")])
    jobs = json.loads(capsys.readouterr().out)["jobs"]
    assert len({j["run_id"] for j in jobs}) == 27
    assert all(j["revision"] == REVISION and "TOTAL_TIMESTEPS" not in j["settings"] for j in jobs)
    assert not state.exists()


@pytest.mark.parametrize(
    ("behavior", "species", "count"),
    [("glide", "quetzalcoatlus_northropi", 1), ("locomote", "stegosaurus_stenops", 10)],
)
def test_offline_all_eligible_species(ctx, behavior, species, count, capsys):
    launch.main(["--species", "all", "--behavior", behavior, "--seeds", "42"])
    jobs = json.loads(capsys.readouterr().out)["jobs"]
    assert len(jobs) == count
    assert species in {job["settings"]["SPECIES"] for job in jobs}
    assert all(job["settings"]["BEHAVIOR"] == behavior for job in jobs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"species": ["unknown"]},
        {"species": [SPECIES, SPECIES]},
        {"seeds": [0, False]},
        {"seeds": [42, 42]},
        {"replay_dashboard": "False"},
        {"campaign": "../path"},
        {"total_timesteps": 42, "run_kind": "quick_test"},
        {"checkpoint_every": 0},
        {"behavior": "mystery"},
        {"species": ["keuppia_levante"], "run_kind": "quick_test"},
        {"species": ["all"], "behavior": "mystery"},
        {"species": ["stegosaurus_stenops"], "behavior": "hold"},
        {"species": ["stegosaurus_stenops"], "algorithm": "sac"},
        {"species": ["quetzalcoatlus_northropi"], "total_timesteps": 799},
        {"species": ["quetzalcoatlus_northropi"], "checkpoint_every": 800},
    ],
)
def test_bad_campaign(overrides):
    with pytest.raises((ValueError, RuntimeError)):
        Campaign(**({"species": [SPECIES], "seeds": [42]} | overrides)).jobs(REVISION)


def test_queues_pending_without_touching_other_sessions(ctx):
    store, client = ctx
    client.slots.append(OTHER)
    args = campaign((42, 43, 44))
    launch.main(args)
    assert client.requests == ["CPU_HIGH", "CPU_HIGH"]
    assert len(list(store.root.glob("*.json"))) == 3
    launch.main(args)
    assert len(client.requests) == client.mount.call_count == 2
    client.slots.remove(OTHER)
    launch.main(args)
    assert client.requests[-1] == "L4"
    assert len(client.slots) == 3
    client.slots.clear()
    launch.main(args)
    assert len(client.logs) == 3
    client.stop.assert_not_called()


def test_refused_gpu_and_credit_reserve(ctx):
    store, client = ctx
    client.refuse.add("L4")
    launch.main(campaign())
    assert client.requests == ["L4", "T4"]
    client.balance = 10
    with pytest.raises(RuntimeError, match="Insufficient"):
        launch.main(campaign((43,)) + ["--min-units", "10"])
    assert len(client.logs) == 1


def test_lost_account_capacity_during_mount(ctx):
    store, client = ctx
    client.mount.side_effect = lambda name: client.slots.append(OTHER)
    with pytest.raises(RuntimeError, match="Capacity"):
        launch.main(campaign() + ["--max-sessions", "1"])
    assert client.slots == [OTHER] and not client.logs
    client.stop.assert_called_once()
    client.mount.side_effect = None
    launch.main(campaign())
    assert client.requests == ["L4", "CPU_HIGH"]


def test_only_release_new_unsubmitted_runtime_if_still_ours(ctx):
    _, client = ctx

    def replaced(name):
        client.slots = [Slot(name, "L4", "other-endpoint")]
        raise RuntimeError("mount failure")

    client.mount.side_effect = replaced
    with pytest.raises(RuntimeError, match="mount failure"):
        launch.main(campaign())
    with pytest.raises(RuntimeError, match="unresolved"):
        launch.main(campaign())
    client.stop.assert_not_called()
    assert client.requests == ["L4"]


def test_unknown_allocation_is_not_retried(ctx):
    _, client = ctx
    client.allocate = Mock(side_effect=RuntimeError("timeout"))
    with pytest.raises(RuntimeError, match="timeout"):
        launch.main(campaign())
    with pytest.raises(RuntimeError, match="unresolved"):
        launch.main(campaign())
    client.allocate.assert_called_once()
    client.mount.assert_not_called()


def test_uncertain_submission_persists_across_processes(ctx):
    store, client = ctx
    client.submit = Mock(side_effect=OSError("lost client"))
    with pytest.raises(OSError):
        launch.main(campaign())
    client.slots.clear()
    launch.main(campaign())
    client.submit.assert_called_once()
    client.stop.assert_not_called()
    with pytest.raises(ValueError, match="different settings"):
        launch.main(campaign() + ["--n-envs", "2"])
    with store.lock(), pytest.raises(RuntimeError, match="Another launcher"), Store(store.root).lock():
        pass


def test_live_markers_and_drive_receipt(ctx, tmp_path, capsys):
    store, client = ctx
    launch.main(campaign())
    run_id = client.logs[0].stem.rsplit("-", 1)[0]
    record = store.load(run_id)
    row = event(run_id, 1, "verified")
    row.update(utc="2026-01-02T11:00:00+00:00", steps=55000, private="do not display")
    client.read_json.return_value = row
    capsys.readouterr()
    status.main(["--state-dir", str(store.root)])
    report = json.loads(capsys.readouterr().out)
    assert report["runs"][0]["status"] == "finishing"
    assert report["runs"][0]["steps"] == 55000 and "private" not in report["runs"][0]
    client.read_json.assert_called_once_with(client.slots[0].name, queue.STATUS_FILE)
    client.slots.clear()
    assert observe(store, record, client, client.inventory())["status"] == "review_interruption"
    receipt = tmp_path / "mesozoic-labs" / "colab-runs" / run_id / "1.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text("")
    assert observe(store, record, client, client.inventory(), tmp_path)["status"] == "check_receipt"
    receipt.write_text(json.dumps(row))
    assert observe(store, record, client, None, tmp_path)["status"] == "offline_snapshot"
    assert observe(store, record, client, client.inventory(), tmp_path)["status"] == "verified_and_released"
    record_event = event(run_id, 1, "failed")
    client.logs[0].write_text("MESOZOIC_STATUS " + json.dumps(record_event) + "\nMESOZOIC_STATUS {")
    assert observe(store, record, client, client.inventory(), tmp_path)["status"] == "failed"
    receipt.write_text(json.dumps(event("another", 1, "verified")))
    assert observe(store, record, client, client.inventory(), tmp_path)["status"] == "check_identity"
    client.read_json.assert_called_once()


def test_resume_after_release_is_explicit_and_idempotent(ctx):
    store, client = ctx
    launch.main(campaign())
    run_id = client.logs[0].stem.rsplit("-", 1)[0]
    args = ["--run-id", run_id, "--stage", "hold", "--after-attempt", "1", "--checkpoint-step", "100", "--submit"]
    with pytest.raises(RuntimeError, match="released"):
        resume.main(args)
    client.slots.clear()
    resume.main(args)
    assert len(store.load(run_id)["attempts"]) == 2
    assert (store.root / (run_id + "-2.py")).exists()
    with pytest.raises(SystemExit):
        resume.main(args)
    assert len(client.logs) == 2 and len(client.requests) == 2


def test_verified_cannot_resume(ctx):
    _, client = ctx
    launch.main(campaign())
    run_id = client.logs[0].stem.rsplit("-", 1)[0]
    client.slots.clear()
    client.logs[0].write_text("MESOZOIC_STATUS " + json.dumps(event(run_id, 1, "verified")))
    with pytest.raises(RuntimeError, match="released"):
        resume.main(["--run-id", run_id, "--after-attempt", "1", "--checkpoint-step", "100", "--submit"])
    client.stop.assert_not_called()
    assert len(client.logs) == 1


def test_hardware_and_resume_validation():
    for limits in [dict(max_sessions=4), dict(min_units=float("nan")), dict(hardware=("T4", "T4"))]:
        with pytest.raises(ValueError):
            Limits(**limits)
    job = Campaign(["keuppia_levante"], [42], run_kind="screen").jobs(REVISION)[0]
    with pytest.raises(ValueError, match="relative"):
        job.script(SOURCE[1], 2, checkpoint="../other.zip")
    assert "hold-5120.zip" in job.script(SOURCE[1], 2, checkpoint="checkpoints/hold-5120.zip")
    land = Campaign([SPECIES], [42]).jobs(REVISION)[0]
    with pytest.raises(ValueError, match="stage"):
        land.script(SOURCE[1], 2, stage="locomote")


def test_reconcile_never_resets_submissions_or_live_sessions(ctx, monkeypatch):
    from deploy.colab import reconcile

    store, client = ctx
    monkeypatch.setattr(reconcile, "Colab", lambda _: client)
    original = client.allocate
    client.allocate = Mock(side_effect=RuntimeError("timeout"))
    with pytest.raises(RuntimeError, match="timeout"):
        launch.main(campaign())
    name = client.allocate.call_args.args[0]
    run_id = next(store.root.glob("*.json")).stem
    argv = ["--state-dir", str(store.root), "--run-id", run_id, "--absent-session", name]
    for slot in [OTHER, Slot(name, "L4", "one")]:
        client.slots = [slot]
        with pytest.raises(SystemExit):
            reconcile.main(argv)
    client.slots.clear()
    reconcile.main(argv)
    client.allocate = original
    launch.main(campaign())
    client.slots.clear()
    with pytest.raises(SystemExit):
        reconcile.main(argv)
    assert len(store.load(run_id)["attempts"]) == 1
    client.stop.assert_not_called()


def test_watch_consumes_only_remaining_capacity(ctx, monkeypatch):
    store, client = ctx
    client.slots = [OTHER]

    def free_slot(seconds):
        assert seconds == 3600
        client.slots.clear()

    monkeypatch.setattr(launch.time, "sleep", free_slot)
    launch.main(campaign() + ["--watch", "--max-sessions", "1"])
    assert client.requests == ["L4"]
    assert len(client.logs) == 1


def test_no_launch_after_credit_change_at_mount(ctx):
    _, client = ctx
    client.mount.side_effect = lambda name: setattr(client, "balance", 0)
    with pytest.raises(RuntimeError, match="credit"):
        launch.main(campaign())
    client.stop.assert_called_once()
    assert not client.logs and not client.slots


def test_client_lost_during_live_training_records_health_without_changing_journal(ctx, capsys, monkeypatch):
    store, client = ctx
    launch.main(campaign())
    log = client.logs[0]
    log.with_suffix(".log.client").write_text(
        json.dumps({"state": "exited", "exit_code": 1, "utc": "2026-01-02T10:20:01+00:00"})
    )
    run_id = log.stem.rsplit("-", 1)[0]
    initial = store.load(run_id)
    marker = event(run_id, 1, "training")
    marker["utc"] = "2026-01-02T10:21:02+00:00"
    marker.update(stage="hold", path=f"/content/drive/MyDrive/mesozoic-labs/logs/{SPECIES}/anatomical/ppo/{run_id}")
    progress = dict(
        stage="hold",
        status="training",
        run_id=run_id,
        seed=42,
        species=SPECIES,
        embodiment="anatomical",
        written_at=marker["utc"],
        timesteps=100000,
        checkpoints={"latest_periodic_timesteps": 100000},
    )
    client.read_json.side_effect = lambda name, path: marker if path == queue.STATUS_FILE else progress

    def release(seconds):
        assert seconds == 60
        client.slots.clear()

    monkeypatch.setattr(status.time, "sleep", release)
    capsys.readouterr()
    status.main(["--state-dir", str(store.root), "--watch", "60", "--stale-after", "5"])
    active, gone = [json.loads(line)["runs"][0] for line in capsys.readouterr().out.splitlines()]
    assert active["client"]["exit_code"] == 1 and "client_exited" in active["issues"]
    assert active["status"] == "active" and active["training"]["checkpoint_step"] == 100000
    assert json.loads(log.with_suffix(".health").read_text())["steps"] == 100000
    assert gone["status"] == "review_interruption"
    assert store.load(run_id) == initial
    client.stop.assert_not_called()
    assert len(client.requests) == 1


def test_resume_without_reviewed_step_spends_nothing(ctx):
    _, client = ctx
    launch.main(campaign())
    run_id = client.logs[0].stem.rsplit("-", 1)[0]
    client.slots.clear()
    with pytest.raises((SystemExit, ValueError)):
        resume.main(["--run-id", run_id, "--after-attempt", "1", "--submit"])
    assert len(client.requests) == 1


@pytest.mark.parametrize("args", [["--watch", "5"], ["--offline", "--watch", "300"], ["--stale-after", "0"]])
def test_bad_watch_options(ctx, args):
    with pytest.raises(SystemExit):
        status.main(args)
