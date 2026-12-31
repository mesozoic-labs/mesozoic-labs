"""Preview the same portable release from a private GCS archive."""

import sys

import pytest

from deploy.batch import hub
from deploy.batch.gcs import GCSStorage
from deploy.batch.tests.fake_bucket import FakeBucket
from environments.shared.tests.conftest import stable_provenance as stable_provenance
from environments.shared.tests.test_hub_bundle import MODEL, make_hub_run


@pytest.mark.parametrize("replicate", [False, True])
def test_gcs_release_preview(tmp_path, monkeypatch, stable_provenance, capsys, replicate):
    bucket = FakeBucket()
    monkeypatch.setattr(hub.Bucket, "connect", lambda name: bucket)
    monkeypatch.setenv("GCS_BUCKET", bucket.name)
    monkeypatch.setattr("environments.shared.hub._client", lambda: pytest.fail("unexpected Hub operation"))
    parent = make_hub_run(tmp_path, monkeypatch)
    child = make_hub_run(tmp_path, monkeypatch, run_id="new-recover", parent=parent)
    runs = [parent, child]
    if replicate:
        runs.append(make_hub_run(tmp_path, monkeypatch, run_id="recover-60", parent=parent, seed=60))
    for run in runs:
        storage = GCSStorage(bucket, run, {"tree": hub.destination(MODEL.species, "certify"), "run_id": run.name})
        storage.open(False)
        storage.publish()
    original = bucket.data.copy()
    (tmp_path / "logs").rename(tmp_path / "offline")
    monkeypatch.setattr(sys, "argv", ["hub", MODEL.species, *(run.name for run in runs[1:])])
    capsys.readouterr()
    hub.main()
    output = capsys.readouterr().out
    assert "Preview only" in output and all(run.name in output for run in runs[1:])
    assert ("replicated" if replicate else "provisional") in output
    assert f"Staged {len(runs)} verified prerequisite archive(s)" in output
    assert bucket.data == original


@pytest.mark.parametrize("ids", [["auto"], ["primary", "../bad"], ["primary", "auto"], ["primary", "primary"]])
def test_validate_all_ids_before_connecting(monkeypatch, ids):
    monkeypatch.setenv("GCS_BUCKET", "test-bucket")
    monkeypatch.setattr(hub.Bucket, "connect", lambda name: pytest.fail("unexpected GCS operation"))
    monkeypatch.setattr(sys, "argv", ["hub", MODEL.species, *ids, "--upload"])
    with pytest.raises(ValueError, match="run ID"):
        hub.main()
