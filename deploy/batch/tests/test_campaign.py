"""Freeze the actual nine-species matrix without launching a trainer."""

import json
import sys
from unittest.mock import Mock

import pytest

from deploy.batch import campaign, launch, worker

IMAGE = "sha256:" + "f" * 64
COMMIT = "e" * 40


@pytest.mark.parametrize("species", ["nanaimoteuthis_haggarti", "keuppia_levante"])
def test_hold_campaign_uses_independent_swimmer_screens(species):
    config = campaign._settings(species, 42)
    assert config.run_kind == "screen"
    assert not config.marine_certification


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "revision", lambda: COMMIT)
    path = tmp_path / "manifest.json"
    receipt = tmp_path / "release.json"
    receipt.write_text(json.dumps({"revision": COMMIT, "image_digest": IMAGE}))
    monkeypatch.setenv("IMAGE_DIGEST", IMAGE)
    monkeypatch.setattr(sys, "argv", ["campaign", str(path), "--receipt", str(receipt)])
    campaign.main()
    return path


def test_full_hold_no_duplicate_identities(frozen):
    rows = json.loads(frozen.read_text())["recipes"]
    assert len(rows) == len({v["recipe_sha256"] for v in rows}) == 27
    for r in rows:
        assert r["budget"] == 11_000_000 and r["training_seed"] in (42, 60, 80)
        assert r["control_hz"] == 100 and r["checkpoint_every"] == r["eval_freq"] == 50000
        assert len(r["evaluation"]) in (40, 2)
        assert set(r.get("selection", [])).isdisjoint(r["evaluation"])


@pytest.mark.parametrize("species", ["keuppia_levante", "velociraptor_mongoliensis"])
def test_locked_job_and_worker_verify_the_same_recipe(tmp_path, monkeypatch, frozen, species):
    cloud = Mock()
    monkeypatch.setenv("PROJECT_ID", "test-project")
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    monkeypatch.delenv("SECRET_VERSION", raising=False)
    monkeypatch.setattr(launch.Deployment, "gcloud", cloud)
    args = ["launch", species, "--seed", "60", "--campaign", str(frozen), "--submit"]
    monkeypatch.setattr(sys, "argv", args)
    launch.main()
    job = json.loads(cloud.call_args.kwargs["data"])
    command = launch._commands(job)
    runnable = job["taskGroups"][0]["taskSpec"]["runnables"][0]
    hashes = runnable["environment"]["variables"][campaign.KEY]
    assert list(json.loads(hashes)["recipes"]) == ["60"]
    monkeypatch.setenv(campaign.KEY, hashes)
    monkeypatch.setattr(worker, "training_logs_root", lambda: tmp_path)
    monkeypatch.setattr(worker.Bucket, "connect", lambda _: worker.Bucket.__new__(worker.Bucket))
    store = Mock()
    store.open.side_effect = InterruptedError("verified before opening storage")
    monkeypatch.setattr(worker, "GCSStorage", Mock(return_value=store))
    monkeypatch.setattr(sys, "argv", command[1:])
    with pytest.raises(InterruptedError):
        worker.main()
    assert worker.GCSStorage.call_args.args[2]["recipe_sha256"] == json.loads(hashes)["recipes"]["60"]
    cloud.return_value = json.dumps({**job, "status": {"state": "FAILED"}})
    _, replacement = launch.replacement(
        launch.Deployment("test-project", "us-central1", IMAGE, bucket="test-bucket"), job["labels"]["run"] + "-0"
    )
    assert replacement["taskGroups"][0]["taskSpec"]["runnables"][0]["environment"] == runnable["environment"]
    swapped = dict(json.loads(hashes), cohort="sha256:" + "0" * 64)
    monkeypatch.setenv(campaign.KEY, json.dumps(swapped))
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    with pytest.raises(ValueError, match="digest"):
        worker.main()
    monkeypatch.setenv(campaign.KEY, hashes)
    monkeypatch.setattr(campaign, "revision", lambda: "d" * 40)
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    with pytest.raises(ValueError, match="digest"):
        worker.main()
    store.open.assert_called_once()


def test_mixed_campaign_and_altered_provenance_rejected(monkeypatch, frozen):
    record = json.loads(frozen.read_text())
    record["recipes"][0]["budget"] -= 1
    frozen.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mixed"):
        campaign.bind(frozen, {}, IMAGE, [60])
    monkeypatch.setenv("IMAGE_DIGEST", "sha256:" + "b" * 64)
    with pytest.raises(SystemExit):
        campaign.main()


def test_pack_binds_each_requested_seed_and_rejects_unlisted_seed(frozen):
    deploy = launch.Deployment("test-project", "us-central1", IMAGE, bucket="test-bucket")
    species = "allosaurus_fragilis"
    job = launch.job(deploy, species, [42, 80], "certify", "meso-" + "c" * 20, checkpoint_every=50000, eval_freq=50000)
    campaign.bind(frozen, job, IMAGE, [42, 80])
    variables = job["taskGroups"][0]["taskSpec"]["runnables"][0]["environment"]["variables"]
    binding = json.loads(variables[campaign.KEY])
    assert set(binding["recipes"]) == {"42", "80"}
    for seed in (42, 80):
        digest = campaign.recipe(species, seed, COMMIT, IMAGE)["recipe_sha256"]
        assert digest == binding["recipes"][str(seed)]
        assert campaign.matches(dict(binding, recipe_sha256=digest, seed=seed), binding["cohort"], species, seed)
    with pytest.raises(ValueError, match="Seed missing"):
        campaign.bind(frozen, job, IMAGE, [42, 81])
