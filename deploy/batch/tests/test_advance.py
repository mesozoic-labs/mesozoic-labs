"""Operator-side progression, without Cloud credentials or training."""

import json
import subprocess
from functools import partial
from unittest.mock import Mock

import pytest

from deploy.batch import advance, launch
from deploy.batch.gcs import GCSStorage
from deploy.batch.tests import test_recount
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.test_launch import RUN, SPECIES, SWIMMER
from deploy.batch.tests.test_launch import cli as cli
from deploy.batch.tests.test_launch import gcs as gcs
from environments.shared.reporting import run_index
from environments.shared.tests.conftest import stable_provenance as stable_provenance
from environments.shared.tests.test_hub_bundle import make_hub_run
from environments.shared.tests.test_run_index import _committed_entry


@pytest.fixture
def bucket(monkeypatch):
    monkeypatch.setattr(
        run_index, "_committed_plant", lambda model: _committed_entry(test_recount._plant(model).to_dict())
    )
    store = FakeBucket()
    monkeypatch.setattr(advance.Bucket, "connect", lambda name: store)
    return store


@pytest.fixture
def publish(bucket, tmp_path, monkeypatch, stable_provenance):
    # The recount fixture normally targets the full curriculum, so its Hold is partial.
    monkeypatch.setattr(
        test_recount, "save_result_bundle", partial(test_recount.save_result_bundle, target_deliverable=1)
    )
    return partial(test_recount.publish, bucket, tmp_path, RUN, 42)


def test_certified_publication_and_handoff_integrity(bucket, publish):
    publish()
    labels = dict(run=RUN, species=SPECIES, seed="42", behavior="hold")
    pair = advance.verified_handoff(bucket, labels, None)
    assert pair["run_id"] == RUN and pair["model_hash"] and pair["normalization_hash"]
    for key, changed in [("seed", "60"), ("behavior", "recover")]:
        with pytest.raises(ValueError, match="No matching certified"):
            advance.verified_handoff(bucket, {**labels, key: changed}, None)
    imported = f"mesozoic-labs/imports/{test_recount.TREE}/{RUN}.zip"
    bucket.data[imported] = b"imported copy"
    with pytest.raises(ValueError, match="Ambiguous prerequisite"):
        advance.verified_handoff(bucket, labels, None)
    del bucket.data[imported]
    checkpoint = next(k for k in bucket.data if k.endswith("best_model_vecnorm.pkl"))
    data = bucket.data[checkpoint]
    bucket.data[checkpoint] = bytes(len(data))
    with pytest.raises(ValueError, match="Corrupt object"):
        advance.verified_handoff(bucket, labels, None)
    del bucket.data[checkpoint]
    with pytest.raises(ValueError, match="conflicting GCS evidence"):
        advance.verified_handoff(bucket, labels, None)


def test_child_must_record_the_certified_parent(tmp_path, monkeypatch, bucket, stable_provenance):
    hold = make_hub_run(tmp_path, monkeypatch, run_id=RUN)
    child = make_hub_run(tmp_path, monkeypatch, run_id="recover-run", parent=hold)
    for path in (hold, child):
        GCSStorage(bucket, path, {"tree": test_recount.TREE, "run_id": path.name}).publish()
    labels = dict(run=RUN, species=SPECIES, seed="42", behavior="hold")
    parent = advance.verified_handoff(bucket, labels, None)
    labels.update(run=child.name, behavior="recover")
    assert advance.verified_handoff(bucket, labels, parent)["run_id"] == child.name
    with pytest.raises(ValueError, match="pinned checkpoint"):
        advance.verified_handoff(bucket, labels, {**parent, "run_id": "wrong-parent"})


def test_offline_preview(gcs, capsys):
    gcs(SPECIES, "--advance-through", "follow").assert_not_called()
    output = capsys.readouterr().out
    assert "hold → recover → locomote → follow_direction" in output and "up to 4 new jobs" in output


@pytest.mark.parametrize(
    "flags",
    [
        (SWIMMER,),
        (SPECIES, "--quick-test"),
        (SPECIES, "--seeds", "42", "43"),
        (SPECIES, "--behavior", "locomote"),
        (SPECIES, "--behavior", "recover"),
        (SPECIES, "--seed", "6042"),
        ("--watch", RUN + "-0", "--seed", "43"),
    ],
)
def test_invalid_progressions_rejected_before_submit(gcs, flags):
    cloud = gcs(SPECIES)
    with pytest.raises(SystemExit):
        gcs(*flags, "--advance-through", "recover", "--submit")
    cloud.assert_not_called()


def test_drive_does_not_support_progression(cli):
    cloud = cli(SPECIES)
    with pytest.raises(SystemExit):
        cli(SPECIES, "--advance-through", "recover", "--submit")
    cloud.assert_not_called()


@pytest.fixture
def batch(monkeypatch, bucket):
    jobs = {}
    states = {}
    monkeypatch.setattr(launch.secrets, "token_hex", lambda n: RUN.removeprefix("meso-"))
    monkeypatch.setattr(advance.time, "sleep", Mock())

    def gcloud(self, action, job_id, *args, data=None):
        if action == "submit":
            if job_id in jobs:
                raise subprocess.CalledProcessError(1, "gcloud")
            jobs[job_id] = json.loads(data)
            return "{}"
        assert action == "describe"
        pending = states.get(job_id)
        state = pending.pop(0) if pending else "SUCCEEDED"
        if state == "UNAVAILABLE":
            raise subprocess.CalledProcessError(1, "gcloud")
        return json.dumps({**jobs[job_id], "status": {"state": state}})

    monkeypatch.setattr(launch.Deployment, "gcloud", gcloud)
    return jobs, states


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "SUCCEEDED"])
def test_gate_miss_or_batch_failure_stops_progression(gcs, batch, publish, state, capsys):
    publish(failed=True)
    jobs, states = batch
    states[RUN + "-0"] = ["UNAVAILABLE", "RUNNING", state]
    with pytest.raises(SystemExit):
        gcs(SPECIES, "--advance-through", "follow", "--submit")
    assert list(jobs) == [RUN + "-0"]
    assert ("did not certify" if state == "SUCCEEDED" else "stopped in") in capsys.readouterr().err


def test_success_without_publication_never_advances(gcs, batch, capsys):
    with pytest.raises(SystemExit):
        gcs(SPECIES, "--advance-through", "recover", "--submit")
    assert len(batch[0]) == 1 and "no published" in capsys.readouterr().err


def test_certified_hold_launches_recover_with_pinned_parent(gcs, batch, publish):
    publish()
    jobs, _ = batch
    with pytest.raises(SystemExit):
        gcs(SPECIES, "--advance-through", "follow", "--submit")
    first, second = jobs.values()
    assert first["labels"]["behavior"] == "hold"
    assert second["labels"]["behavior"] == "recover" and launch._option(second, "--trunk-from") == RUN


def test_resume_only_replaces_the_interrupted_job(gcs, batch, publish):
    jobs, states = batch
    gcs(SPECIES, "--submit")
    states[RUN + "-0"] = ["FAILED"]
    publish()
    with pytest.raises(SystemExit):  # The new Recover job has no published result.
        gcs("--resume", RUN + "-0", "--advance-through", "recover", "--submit")
    original, retry, child = jobs.values()
    assert launch._commands(retry) == [*launch._commands(original), "--resume"]
    assert "--resume" not in launch._commands(child)
    assert launch._option(child, "--trunk-from") == RUN


def test_reattach_reuses_exact_jobs_and_settings(gcs, batch, monkeypatch, capsys):
    jobs, _ = batch
    checked = []

    def verify(bucket, labels, parent):
        assert parent == ({"run_id": checked[-1]} if checked else None)
        checked.append(labels["run"])
        return {"run_id": labels["run"]}

    monkeypatch.setattr(advance, "verified_handoff", verify)
    gcs(
        SPECIES,
        "--seed",
        "60",
        "--advance-through",
        "follow",
        "--checkpoint-every",
        "60000",
        "--eval-freq",
        "50000",
        "--final-only",
        "--timeout-hours",
        "22",
        "--submit",
    )
    assert [job["labels"]["behavior"] for job in jobs.values()] == ["hold", "recover", "locomote", "follow_direction"]
    parent = None
    for job_id, spec in jobs.items():
        assert launch._option(spec, "--trunk-from") == parent
        assert launch._option(spec, "--checkpoint-every") == "60000" and launch._option(spec, "--eval-freq") == "50000"
        assert "--final-only" in launch._commands(spec) and launch._option(spec, "--seed") == "60"
        assert spec["taskGroups"][0]["taskSpec"]["maxRunDuration"] == "79200s"
        parent = spec["labels"]["run"]
        assert job_id == parent + "-0"
    checked.clear()
    gcs("--watch", RUN + "-0", "--advance-through", "follow", "--submit")
    assert len(jobs) == len(checked) == 4
    list(jobs.values())[1]["labels"]["seed"] = "43"
    checked.clear()
    with pytest.raises(SystemExit):
        gcs("--watch", RUN + "-0", "--advance-through", "follow", "--submit")
    assert checked == [RUN] and "planned recipe" in capsys.readouterr().err
