"""A marine recovery point preserves the scored panel and every candidate."""

import json
from io import BytesIO
from zipfile import ZipFile

import pytest

from deploy.batch.gcs import GCSStorage
from deploy.batch.storage import Storage, run_files
from deploy.batch.tests.fake_bucket import FakeBucket
from deploy.batch.tests.fake_drive import FakeDrive

TREE = "keuppia_levante/anatomical/ppo_screen"
SUMMARY = "reports/summary.json"


@pytest.mark.parametrize("backend", [FakeBucket, FakeDrive])
def test_periodic_swimmer_recovery_preserves_every_screen(tmp_path, backend):
    client = backend()

    def store(vm):
        run = tmp_path / vm / TREE / "test"
        identity = {"tree": TREE, "seed": 42}
        if isinstance(client, FakeBucket):
            return GCSStorage(client, run, identity, marker=SUMMARY)
        return Storage(client, "recovery", "target", run, identity)

    first = store("first")
    first.open(False)
    (first.run / "checkpoints").mkdir(parents=True)
    (first.run / "learning.csv").write_text("changing")
    for step in (16384, 32768):
        policy = f"checkpoints/hold-{step}.zip"
        (first.run / policy).write_text(policy)
        trial = (first.run / policy).with_suffix("")
        (trial / "evaluation").mkdir(parents=True)
        (trial / "evaluation/policy-123-2ms.json").write_text(f"trial-{step}")
        (trial / "screen.json").write_text(f"screen-{step}")
        (first.run / "batch.json").write_text(json.dumps({"steps": step}))
        first.snapshot(step, checkpoint=policy)
    if isinstance(client, FakeBucket):
        # A screen's raw evidence is transferred once, independent of run length.
        assert len(client.data) == 2
        with ZipFile(BytesIO(list(client.data.values())[-1])) as archive:
            assert all("16384" not in name for name in archive.namelist())
    fresh = store("fresh")
    fresh.open(True)
    assert fresh.restore() == (32768, False)
    assert {name: file.read_text() for name, file in run_files(fresh.run)} == {
        name: file.read_text() for name, file in run_files(first.run) if name != "learning.csv"
    }

    if isinstance(client, FakeBucket):
        # A surviving latest policy alone would silently erase prior candidates.
        first_key = next(iter(client.data))
        client.checksums[first_key] = "bad"
        broken = store("broken")
        with pytest.raises(ValueError, match="mismatched swimmer evidence"):
            broken.restore()
        assert not broken.run.exists()

    with pytest.raises(ValueError):
        first.snapshot(32768, final=True, checkpoint=policy)
    (first.run / "reports").mkdir()
    (first.run / SUMMARY).write_text("{}")
    first.snapshot(33000, final=True)
    retry = store("retry")
    retry.open(True)
    assert retry.restore() == (33000, True)
    assert {name for name, _ in run_files(retry.run)} == {name for name, _ in run_files(first.run)}
    retry.publish()
    if isinstance(client, FakeBucket):
        assert list(client.data)[-1] == retry.prefix + SUMMARY
    with pytest.raises(FileExistsError):
        store("duplicate").open(True)


def test_snapshot_does_not_read_files_outside_the_run(tmp_path):
    store = GCSStorage(FakeBucket(), tmp_path / "test", {"tree": TREE}, marker=SUMMARY)
    store.run.mkdir()
    outside = tmp_path / "external.zip"
    outside.write_text("private")
    (store.run / "link.zip").symlink_to(outside)
    for path in (outside, "../external.zip", "link.zip"):
        with pytest.raises(ValueError):
            store.snapshot(512, checkpoint=path)
    assert not store.client.data
