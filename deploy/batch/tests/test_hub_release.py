"""Exercise the release workflow with sealed GCS evidence and a local Hub."""

import hashlib
import json
import re

import pytest

from deploy.batch import hub_release
from deploy.batch.bucket import Bucket
from deploy.batch.gcs import MANIFEST, GCSStorage
from deploy.batch.recipe import destination
from deploy.batch.tests.fake_bucket import FakeBucket
from environments.shared import hub
from environments.shared.tests.conftest import stable_provenance as stable_provenance
from environments.shared.tests.test_hub import REPO, REVISION, download
from environments.shared.tests.test_hub import remote as remote
from environments.shared.tests.test_hub_bundle import MODEL, make_hub_run

CODE = re.compile(r"\b[0-9a-f]{24}\b")
SEEDS = (54, 50, 58)
TOKEN = "test-token-must-never-be-printed"


@pytest.fixture
def summary(tmp_path, monkeypatch):
    path = tmp_path / "summary.md"
    for key in ("DEFAULT_SEED", "VISIBILITY", "MODE", "APPROVAL", "HF_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    monkeypatch.setenv("SPECIES", MODEL.species)
    monkeypatch.setenv("BEHAVIOR", "hold")
    monkeypatch.setenv("RUN_IDS", ",".join(f"run-{seed}" for seed in SEEDS))
    monkeypatch.setenv("GITHUB_SHA", "c" * 40)
    monkeypatch.setenv("PUBLISHER_SHA", "e" * 40)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(path))
    return path


@pytest.fixture
def bucket(tmp_path, monkeypatch, stable_provenance):
    store = FakeBucket()
    tree = destination(MODEL.species, "certify")
    for seed in SEEDS:
        run = make_hub_run(tmp_path, monkeypatch, run_id=f"run-{seed}", seed=seed)
        GCSStorage(store, run, {"tree": tree, "run_id": run.name}).publish()
    (tmp_path / "logs").rename(tmp_path / "offline")
    monkeypatch.setattr(Bucket, "connect", lambda name: store)
    return store


def _preview(summary, monkeypatch):
    with monkeypatch.context() as preview:
        preview.setattr(hub, "_client", lambda: pytest.fail("Preview contacted the Hub"))
        hub_release.main()
    review = summary.read_text()
    assert REPO in review and all(f"run-{seed}" in review for seed in SEEDS)
    (code,) = CODE.findall(review)
    summary.write_text("")
    monkeypatch.setenv("MODE", "publish")
    monkeypatch.setenv("APPROVAL", code)
    monkeypatch.setenv("HF_TOKEN", TOKEN)


@pytest.mark.parametrize(("seed", "visibility"), [("", "private"), ("50", "public")])
def test_review_three_seeds_then_publish(summary, bucket, remote, monkeypatch, capsys, tmp_path, seed, visibility):
    original = bucket.data.copy()
    monkeypatch.setenv("DEFAULT_SEED", seed)
    if visibility == "public":
        monkeypatch.setenv("VISIBILITY", visibility)
    _preview(summary, monkeypatch)
    assert not remote.exists()
    hub_release.main()
    result = summary.read_text()
    assert REVISION in result
    captured = capsys.readouterr()
    assert TOKEN not in result + captured.out + captured.err
    assert hub._client().HfApi().private == (visibility == "private")
    release = json.loads((remote / "hold/release.json").read_text())
    assert release["status"] == "replicated"
    assert release["seeds"] == {str(n): f"run-{n}" for n in SEEDS}
    assert download(tmp_path / "restored").training_seed == int(seed or SEEDS[0])
    assert bucket.data == original


def test_review_includes_shared_parent_before_upload(summary, tmp_path, monkeypatch, stable_provenance):
    store = FakeBucket()
    monkeypatch.setattr(Bucket, "connect", lambda name: store)
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Preview contacted the Hub"))
    tree = destination(MODEL.species, "certify")
    parent = make_hub_run(tmp_path, monkeypatch, run_id="parent-hold")
    children = [
        make_hub_run(tmp_path, monkeypatch, run_id=f"recover-{seed}", parent=parent, seed=seed) for seed in SEEDS
    ]
    for run in [parent, *children]:
        GCSStorage(store, run, {"tree": tree, "run_id": run.name}).publish()
    (tmp_path / "logs").rename(tmp_path / "offline")
    monkeypatch.setenv("BEHAVIOR", "recover")
    monkeypatch.setenv("RUN_IDS", ", ".join(run.name for run in children))
    hub_release.main()
    review = summary.read_text()
    assert review.count("parent-hold") == 1
    assert review.count("sha256:") == 4
    assert CODE.search(review)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("APPROVAL", "0" * 24),
        ("VISIBILITY", "public"),
        ("DEFAULT_SEED", "50"),
        ("RUN_IDS", "run-54,run-50"),
        ("PUBLISHER_SHA", "d" * 40),
        ("GITHUB_SHA", "d" * 40),
    ],
)
def test_refuses_unapproved_publication(summary, bucket, monkeypatch, key, value):
    _preview(summary, monkeypatch)
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Unexpected Hub operation"))
    with pytest.raises(ValueError, match="Approval does not match"):
        hub_release.main()


def test_approval_binds_the_actual_archives(summary, bucket, monkeypatch):
    _preview(summary, monkeypatch)
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Unexpected Hub operation"))
    # A byte change that leaves every scientific check valid must still require a fresh review.
    key = next(k for k in bucket.data if k.endswith(f"run-58/{MANIFEST}"))
    bucket.data[key] += b"\n"
    bucket.checksums[key] = hashlib.sha256(bucket.data[key]).hexdigest()
    with pytest.raises(ValueError, match="Approval does not match"):
        hub_release.main()


def test_provisional_seed_has_no_approval_code(summary, bucket, monkeypatch):
    monkeypatch.setenv("RUN_IDS", "run-54")
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Unexpected Hub operation"))
    hub_release.main()
    review = summary.read_text()
    assert "provisional" in review.lower() and not CODE.search(review)
    monkeypatch.setenv("MODE", "publish")
    monkeypatch.setenv("APPROVAL", "0" * 24)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    with pytest.raises(ValueError, match="(?i)provisional"):
        hub_release.main()


@pytest.mark.parametrize(("key", "value"), [("BEHAVIOR", "recover"), ("DEFAULT_SEED", "72")])
def test_requested_behavior_and_default_must_be_present(summary, bucket, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Unexpected Hub operation"))
    with pytest.raises(ValueError):
        hub_release.main()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MODE", "submit"),
        ("VISIBILITY", "shared"),
        ("RUN_IDS", "run-54,../run-58"),
        ("RUN_IDS", "run-54,run-54"),
        ("RUN_IDS", ""),
        ("RUN_IDS", "run-54,,run-58"),
        ("SPECIES", "../velociraptor"),
        ("BEHAVIOR", "unknown"),
        ("DEFAULT_SEED", "-1"),
        ("GCS_BUCKET", "gs://test-bucket"),
        ("GITHUB_SHA", "main"),
        ("PUBLISHER_SHA", ""),
        ("APPROVAL", "0" * 24),
    ],
)
def test_invalid_inputs_fail_before_gcs(summary, monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(Bucket, "connect", lambda name: pytest.fail("Unexpected GCS operation"))
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Unexpected Hub operation"))
    with pytest.raises(ValueError):
        hub_release.main()


@pytest.mark.parametrize(("code", "token"), [("", TOKEN), ("0" * 24, "")])
def test_publish_requires_code_and_token_before_gcs(summary, monkeypatch, code, token):
    monkeypatch.setenv("MODE", "publish")
    monkeypatch.setenv("APPROVAL", code)
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(Bucket, "connect", lambda name: pytest.fail("Unexpected GCS operation"))
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("Unexpected Hub operation"))
    with pytest.raises(ValueError, match="approval code|HF_TOKEN"):
        hub_release.main()
