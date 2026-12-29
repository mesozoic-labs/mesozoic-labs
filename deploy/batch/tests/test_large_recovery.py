"""Oversized final recovery must be complete before publication can begin."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from deploy.batch import gcs, sealed
from deploy.batch.storage import run_files
from deploy.batch.tests.fake_bucket import FakeBucket


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(gcs, "MAX_ARCHIVE_BYTES", 512)
    run = tmp_path / "original" / "trial"
    run.mkdir(parents=True)
    (run / "policy.zip").write_bytes(b"first")
    return gcs.GCSStorage(FakeBucket(), run, {"tree": "test/ppo", "run_id": run.name})


def test_oversized_periodic_save_preserves_previous_snapshot_and_retries_after_pruning(store, tmp_path, capsys):
    store.snapshot(100)
    policy = store.run / "policy.zip"
    policy.write_bytes(b"x" * 513)  # Compressible, but too large to extract.
    store.snapshot(200)
    assert "Training continues" in capsys.readouterr().out
    assert len(store.client.data) == 1
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    assert retry.restore() == (100, False)
    assert (retry.run / policy.name).read_bytes() == b"first"
    policy.write_bytes(b"third")
    store.snapshot(300)
    assert len(store.client.data) == 2


@pytest.mark.parametrize("payload", [b"x" * 513, bytes(range(256))], ids=["expanded", "zip-overhead"])
@pytest.mark.parametrize("marker", [gcs.MANIFEST, "reports/summary.json"])
def test_oversized_final_preserves_all_files_and_publishes_marker_last(store, payload, marker, tmp_path):
    store.marker = marker
    (store.run / "policy.zip").write_bytes(payload)
    manifest = store.run / marker
    manifest.parent.mkdir()
    manifest.write_text('{"files": []}')
    (store.run / "empty").touch()
    store.snapshot(300, final=True)
    assert all(len(v) <= 512 for k, v in store.client.data.items() if k.endswith(".gz"))
    assert list(store.client.data)[-1].startswith(store.recovery + "sealed-")
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity, marker=marker)
    retry.open(resume=True)
    assert retry.restore() == (300, True)
    retry.publish()
    published = {k: v for k, v in store.client.data.items() if k.startswith(store.prefix)}
    assert published == {store.prefix + name: path.read_bytes() for name, path in run_files(store.run)}
    assert list(published)[-1] == store.prefix + marker


def _large_run(store):
    store.snapshot(100)
    (store.run / "policy.zip").write_bytes(bytes(range(256)) * 3)
    manifest = store.run / gcs.MANIFEST
    manifest.parent.mkdir()
    manifest.write_text('{"files": []}')


def test_lost_seal_write_reuses_shards_and_retains_prior_recovery(store, tmp_path, monkeypatch):
    _large_run(store)
    upload = store.client.upload

    def interrupt(key, path):
        if key.startswith(store.recovery + "sealed-"):
            raise OSError("connection lost")
        upload(key, path)

    with monkeypatch.context() as patch:
        patch.setattr(store.client, "upload", interrupt)
        with pytest.raises(OSError, match="connection lost"):
            store.snapshot(200, final=True)
    assert not store.client.list(store.prefix)
    assert len(store.client.list(store.recovery + "parts/")) == 2  # three identical pieces, plus the marker
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    assert retry.restore() == (100, False)
    # The create-only fake rejects any second upload of a part or inventory.
    store.snapshot(200, final=True)
    store.snapshot(200, final=True)
    assert len(store.client.list(store.recovery + "parts/")) == 2


@pytest.mark.parametrize("damage", ["missing", "content", "inventory", "foreign", "oversized", "conflict"])
def test_bad_seal_never_reverts_to_training(store, tmp_path, damage):
    _large_run(store)
    store.snapshot(200, final=True)
    bucket = store.client
    part = bucket.list(store.recovery + "parts/")[0]["name"]
    seal = bucket.list(store.recovery + "sealed-")[0]["name"]
    identity = dict(store.identity)
    if damage == "missing":
        del bucket.data[part]
    elif damage == "content":
        bucket.data[part] = b"corrupt"
    elif damage == "oversized":
        bucket.data[part] = b"x" * 513
    elif damage == "inventory":
        bucket.data[seal] = b"{}"
    elif damage == "conflict":
        bucket.data[seal + ".other"] = bucket.data[seal]
    else:
        identity["seed"] = 99
    retry = gcs.GCSStorage(bucket, tmp_path / "retry" / "trial", identity)
    with pytest.raises((RuntimeError, ValueError)):
        retry.restore()
    assert not retry.run.exists()
    assert not bucket.list(store.prefix)


@pytest.mark.parametrize("damage", ["path", "digest", "marker", "negative-length"])
def test_inventory_checked_even_if_transfer_hash_matches(store, tmp_path, damage):
    _large_run(store)
    store.snapshot(200, final=True)
    bucket = store.client
    seal = bucket.list(store.recovery + "sealed-")[0]["name"]
    record = json.loads(bucket.data.pop(seal))
    if damage == "path":
        record["files"]["../escape"] = record["files"].pop("policy.zip")
    elif damage == "digest":
        record["files"]["policy.zip"][1] = "0" * 64
    elif damage == "negative-length":
        record["files"]["policy.zip"][0] = -1
    else:
        del record["files"][store.marker]
    data = json.dumps(record).encode()
    digest = hashlib.sha256(data).hexdigest()
    key = f"{store.recovery}sealed-{digest}.json"
    bucket.data[key], bucket.checksums[key] = data, digest
    retry = gcs.GCSStorage(bucket, tmp_path / "retry" / "trial", store.identity)
    with pytest.raises(
        ValueError, match="path|Damaged sealed file|Invalid sealed inventory|Invalid sealed file length"
    ):
        retry.restore()
    assert not retry.run.exists()


def test_changed_tree_refuses_publication(store):
    _large_run(store)
    store.snapshot(200, final=True)
    (store.run / "policy.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        store.publish()
    assert not store.client.list(store.prefix)


def test_oversized_snapshot_is_never_downloaded(store, tmp_path, monkeypatch):
    store.client.data[store.recovery + "100.zip"] = b"x" * 513
    monkeypatch.setattr(store.client, "download", Mock(side_effect=AssertionError("downloaded")))
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    with pytest.raises(RuntimeError, match="fresh run ID"):
        retry.restore()


def test_recovery_integrity_errors_are_fatal(store, monkeypatch):
    monkeypatch.setattr(store.client, "upload", Mock(side_effect=ValueError("checksum mismatch")))
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.snapshot(100, final=True)


@pytest.mark.parametrize("change", ["overwrite", "append"])
def test_mutation_between_parts_never_seals_unrestorable_result(store, monkeypatch, change):
    _large_run(store)
    policy = store.run / "policy.zip"
    upload = store.client.upload

    def mutate(key, path):
        upload(key, path)
        if key.startswith(store.recovery + "parts/"):
            data = policy.read_bytes()
            policy.write_bytes(data[:-1] + b"!" if change == "overwrite" else data + b"!")

    monkeypatch.setattr(store.client, "upload", mutate)
    with pytest.raises(ValueError, match="changed while sealing"):
        store.snapshot(200, final=True)
    assert not store.client.list(store.recovery + "sealed-")
    assert not store.client.list(store.prefix)


def test_restore_checks_space_before_downloading_parts(store, tmp_path, monkeypatch):
    _large_run(store)
    store.snapshot(200, final=True)
    retry = gcs.GCSStorage(store.client, tmp_path / "retry" / "trial", store.identity)
    monkeypatch.setattr(sealed.shutil, "disk_usage", lambda _: Mock(free=1))
    download = Mock(wraps=store.client.download)
    monkeypatch.setattr(store.client, "download", download)
    with pytest.raises(OSError, match="Insufficient disk space"):
        retry.restore()
    assert download.call_count == 1  # Only the inventory.
    assert not retry.run.exists()
