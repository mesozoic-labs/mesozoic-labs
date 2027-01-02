"""Plan and execute the flight worker without credentials or Cloud Storage."""

import json
from dataclasses import replace

import pytest

from deploy.batch import aerial, launch
from deploy.batch.bucket import Bucket
from deploy.batch.recipe import batch_species

from .fake_bucket import FakeBucket

DEPLOY = launch.Deployment("test-project", "us-central1", "sha256:" + "a" * 64, bucket="test-bucket")
SPECIES = "quetzalcoatlus_northropi"


def plan(behavior="hold", parent=None, **changes):
    options = dict(
        deploy=DEPLOY,
        species=SPECIES,
        seed=0,
        run_id="meso-flight",
        behavior=behavior,
        steps=aerial.QUICK_STEPS,
        parent=parent,
    )
    return aerial.job(**{**options, **changes})


@pytest.mark.parametrize("behavior", aerial.BEHAVIORS)
def test_aerial_jobs_are_opt_in_single_seed_and_final_only(behavior):
    assert SPECIES not in batch_species()
    spec = plan(behavior, steps=aerial.FULL_STEPS)
    assert spec["labels"] == dict(species=SPECIES, behavior=behavior, kind="aerial", seed="0", run="meso-flight")
    task = spec["taskGroups"][0]["taskSpec"]
    assert task["maxRetryCount"] == 0 and task["maxRunDuration"] == "3600s"
    assert task["environment"] == {"variables": {"GCS_BUCKET": DEPLOY.bucket}}
    command = launch._commands(spec)
    assert command[:2] == ["-m", "deploy.batch.aerial"]
    assert command[-2:] == ["--steps", "32000"]


@pytest.mark.parametrize(
    "changes",
    [
        {"deploy": replace(DEPLOY, bucket=None, version="1")},
        {"species": "tyrannosaurus_rex"},
        {"behavior": "land"},
        {"seed": [1, 2]},
        {"seed": -1},
        {"steps": 0},
        {"steps": 750},
        {"parent": "meso-other"},
        {"behavior": "recover", "parent": "../hold"},
        {"behavior": "recover", "parent": "meso-" + "d" * 20 + "-0"},
        {"run_id": "../flight"},
        {"behavior": "recover", "parent": "meso-flight"},
        {"timeout_hours": 0},
    ],
)
def test_invalid_request_fails_during_planning(changes):
    with pytest.raises(ValueError):
        plan(**changes)


def test_worker_executes_generated_commands_and_checks_published_parents(tmp_path, monkeypatch, capsys):
    bucket = FakeBucket()
    monkeypatch.setattr(Bucket, "connect", lambda name: bucket)
    monkeypatch.setenv("GCS_BUCKET", bucket.name)
    monkeypatch.setenv("MESOZOIC_LOGS_ROOT", str(tmp_path))

    def execute(behavior, run_id, parent=None):
        command = launch._commands(plan(behavior, parent, run_id=run_id))
        monkeypatch.setattr("sys.argv", command[1:])
        aerial.main()
        result = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert result["science"] == "screen_only" and result["publication"] == "verified"
        assert result["execution"] == "completed" and result["run_id"] == run_id
        root = f"mesozoic-labs/logs/{SPECIES}/anatomical/ppo_screen/{run_id}/"
        assert list(bucket.data)[-1] == root + aerial.SUMMARY
        summary = json.loads(bucket.data[root + aerial.SUMMARY])
        assert summary["behavior"] == behavior and summary["parent"] == parent
        assert summary["policy"]["trials"] == summary["scripted"]["trials"]
        assert {entry["path"] for entry in summary["files"]} == set(aerial.FILES)
        for entry in summary["files"]:
            assert bucket.checksums[root + entry["path"]] == entry["sha256"]
        return root

    root = execute("hold", "meso-first")
    child = execute("recover", "meso-second", "meso-first")
    assert json.loads(bucket.data[child + "run.json"])["warm_start"]["behavior"] == "hold"
    with pytest.raises(FileExistsError):
        execute("hold", "meso-first")
    with pytest.raises(ValueError, match="parent"):
        execute("locomote", "meso-wrong", "meso-first")
    bucket.data[root + "policy.zip"] = b"corrupt"
    with pytest.raises(ValueError, match="Corrupt"):
        execute("recover", "meso-bad", "meso-first")
    assert not any("/meso-bad/" in name for name in bucket.data)


def test_launch_previews_without_credentials_or_cloud_calls(monkeypatch, capsys):
    monkeypatch.setenv("PROJECT_ID", DEPLOY.project)
    monkeypatch.setenv("GCS_BUCKET", DEPLOY.bucket)
    monkeypatch.setenv("IMAGE_DIGEST", DEPLOY.digest)
    monkeypatch.delenv("SECRET_VERSION", raising=False)
    monkeypatch.setattr(launch.Deployment, "gcloud", lambda *a, **kw: pytest.fail("unexpected cloud call"))
    args = ["launch", SPECIES, "--behavior", "follow_direction", "--trunk-from", "meso-locomote"]
    monkeypatch.setattr("sys.argv", args)
    launch.main()
    printed = capsys.readouterr().out
    assert all(
        text in printed
        for text in ("800 decisions", "Aerial run ID", "seed 0", "meso-locomote", "final files only", "Preview only")
    )
    for invalid in (["--total-timesteps", "10"], ["--seeds", "1", "2"], ["--quick-test"], ["--record-forces"]):
        monkeypatch.setattr("sys.argv", [*args, *invalid, "--submit"])
        with pytest.raises(SystemExit, match="2"):
            launch.main()
