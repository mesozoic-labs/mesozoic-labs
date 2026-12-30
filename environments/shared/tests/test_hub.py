"""Exercise a complete Hub release against local storage without tokens or a network."""

from __future__ import annotations

import json
import shutil
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from environments.shared import hub, hub_inference
from environments.shared.result_bundle import sha256_file, verify_artifact_manifest
from environments.shared.run_layout import RunLayout

from .test_hub_bundle import MODEL, make_hub_run

pytestmark = pytest.mark.usefixtures("stable_provenance")
REVISION = "a" * 40
REPO = "mesozoic-labs/velociraptor-mongoliensis-anatomical-ppo"


@pytest.fixture
def remote(tmp_path, monkeypatch):
    root = tmp_path / "remote"

    class FakeHub:
        private = True

        def HfApi(self):
            return self

        def create_repo(self, *, repo_id, repo_type, private, exist_ok):
            assert repo_id == REPO and repo_type == "model" and exist_ok
            if not root.exists():
                self.private = private
                root.mkdir()

        def model_info(self, repo_id):
            assert repo_id == REPO
            return SimpleNamespace(
                private=self.private,
                siblings=[SimpleNamespace(rfilename=p.name) for p in root.iterdir()],
                sha="b" * 40,
            )

        def upload_folder(self, *, repo_id, folder_path, commit_message, parent_commit):
            assert repo_id == REPO and parent_commit == "b" * 40
            assert "certified" in commit_message
            shutil.copytree(folder_path, root, dirs_exist_ok=True)
            return SimpleNamespace(oid=REVISION)

        def hf_hub_download(self, *, repo_id, filename, revision):
            assert repo_id == REPO and revision == REVISION
            return str(root / filename)

    client = FakeHub()
    monkeypatch.setattr(hub, "_client", lambda: client)
    return root


def download(out, **overrides):
    args = dict(behavior="hold", revision=REVISION, output_dir=out, trust_repo=True)
    return hub.download_model(MODEL, **{**args, **overrides})


def test_publish_and_restore_portable_chain(tmp_path, monkeypatch, remote):
    hold = make_hub_run(tmp_path, monkeypatch)
    reports = RunLayout(hold).reports_dir
    reports.mkdir(exist_ok=True)
    (reports / "private.mp4").write_bytes(b"exclude")
    recover = make_hub_run(tmp_path, monkeypatch, run_id="new-recover", parent=hold)
    assert hub.publish_model(hold) == REVISION
    assert "stable-baselines3" in (remote / "README.md").read_text()
    (remote / "README.md").write_text("custom card")
    hub.publish_model(recover)
    assert (remote / "README.md").read_text() == "custom card"
    assert (remote / "hold/release.json").exists()
    assert "new-recover" in (remote / "recover/README.md").read_text()
    assert len(list((remote / "runs").glob("*.zip"))) == 2
    (tmp_path / "logs").rename(tmp_path / "offline")
    output = tmp_path / "download"
    loaded = download(output, behavior="recover")
    assert loaded.run_dir == MODEL.path(output) / "ppo" / recover.name
    assert loaded.behavior == "recover"
    assert loaded.policy.is_file() and loaded.vecnormalize.is_file()
    for run in (loaded.run_dir, loaded.run_dir.parent / hold.name):
        assert verify_artifact_manifest(run)["status"] == "complete"
        assert not (RunLayout(run).reports_dir / "private.mp4").exists()
    with pytest.raises(FileExistsError):
        download(output)
    loaded.vecnormalize.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after download"):
        loaded.load()


def test_load_pretrained_uses_the_verified_pair(tmp_path, monkeypatch, remote):
    hub.publish_model(make_hub_run(tmp_path, monkeypatch), public=True)

    def load(run_dir, stage_id, policy, normalizer):
        assert stage_id == "hold"
        assert policy.is_relative_to(run_dir) and normalizer.is_relative_to(run_dir)
        return policy.read_bytes(), normalizer.read_bytes()

    monkeypatch.setattr(hub_inference, "load_policy", load)
    policy, stats = hub.load_pretrained(MODEL, behavior="hold", revision=REVISION, trust_repo=True)
    assert policy and stats
    with pytest.raises(ValueError, match="visibility"):
        hub.publish_model(MODEL.path(tmp_path / "logs") / "ppo/20261121_175147")


@pytest.mark.parametrize("change", ["policy", "wrong_species", "traversal", "archive", "unexpected", "path"])
def test_corrupt_or_misdirected_release_never_installed(tmp_path, monkeypatch, remote, change):
    hub.publish_model(make_hub_run(tmp_path, monkeypatch))
    output = tmp_path / "restored"
    path = remote / "hold/seeds/42.json"
    record = json.loads(path.read_text())
    entry = record["archives"][0]
    archive = next((remote / "runs").glob("*.zip"))
    if change == "policy":
        record["policy"] = "../other.zip"
    elif change == "wrong_species":
        record["species"] = "tyrannosaurus_rex"
    elif change == "traversal":
        entry["run_id"] = "../../foreign"
    elif change == "archive":
        archive.write_bytes(b"incomplete")
    else:
        with ZipFile(archive, "a") as stream:
            stream.writestr("reports/extra" if change == "unexpected" else "../unsafe", b"not evidence")
        entry["sha256"] = sha256_file(archive)
        archive.rename(archive.with_name(entry["sha256"][7:] + ".zip"))
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        download(output)
    assert not output.exists()
    assert not list(tmp_path.rglob("unsafe"))


def test_rejects_untrusted_and_moving_revisions_before_network(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("unexpected network"))
    with pytest.raises(ValueError, match="trust_repo"):
        download(tmp_path / "logs", trust_repo=False)
    with pytest.raises(ValueError, match="commit SHA"):
        download(tmp_path / "logs", revision="main")


def test_cli_defaults_to_offline_and_rejects_damaged_publish(tmp_path, monkeypatch, capsys):
    run = make_hub_run(tmp_path, monkeypatch)
    monkeypatch.setattr(hub, "_client", lambda: pytest.fail("unexpected network"))
    monkeypatch.setattr(sys, "argv", ["hub", "publish", str(run)])
    hub.main()
    output = capsys.readouterr().out
    assert "Preview only" in output and REPO in output
    (run / "provenance.json").write_text("{}")
    with pytest.raises(ValueError):
        hub.publish_model(run)


def test_cli_round_trip(tmp_path, monkeypatch, remote, capsys):
    run = make_hub_run(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["hub", "publish", str(run), "--upload", "--public"])
    hub.main()
    assert REVISION in capsys.readouterr().out
    dest = tmp_path / "download"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hub",
            "load",
            "--species",
            MODEL.species,
            "--embodiment",
            MODEL.embodiment,
            "--behavior",
            "hold",
            "--revision",
            REVISION,
            "--trust-repo",
            "--output-dir",
            str(dest),
        ],
    )
    hub.main()
    assert str(MODEL.path(dest) / "ppo" / run.name) in capsys.readouterr().out


def test_publish_three_seeds_pick_default_and_load_one(tmp_path, monkeypatch, remote):
    runs = [make_hub_run(tmp_path, monkeypatch, run_id=f"run-{n}", seed=n) for n in (54, 50, 58)]
    monkeypatch.setattr(sys, "argv", ["hub", "publish", *map(str, runs), "--upload"])
    hub.main()
    release = json.loads((remote / "hold/release.json").read_text())
    assert release["default_seed"] == 54
    assert release["seeds"] == {"54": "run-54", "50": "run-50", "58": "run-58"}
    assert release["status"] == "replicated"
    assert download(tmp_path / "default").run_dir.name == "run-54"
    other = download(tmp_path / "second", seed=58)
    assert other.run_dir.name == "run-58"
    assert list(other.run_dir.parent.iterdir()) == [other.run_dir]
    # Only the latest explicit group is counted, and earlier seeds remain individually accessible.
    hub.publish_model(runs[1])
    assert download(tmp_path / "third", seed=54).run_dir.name == "run-54"
    assert len(list((remote / "runs").glob("*.zip"))) == 3
    assert json.loads((remote / "hold/release.json").read_text())["seeds"] == {"50": "run-50"}


def test_duplicate_seed_never_reaches_hub(tmp_path, monkeypatch, remote):
    original = make_hub_run(tmp_path, monkeypatch)
    retry = make_hub_run(tmp_path, monkeypatch, run_id="retry")
    with pytest.raises(ValueError, match="Duplicate"):
        hub.publish_model(original, replicates=[retry])
    assert not remote.exists()
