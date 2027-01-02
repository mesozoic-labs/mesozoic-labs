"""Training health is read-only and independent of release and resume decisions."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from deploy.colab.monitor import training_health

NOW = datetime(2026, 11, 10, tzinfo=timezone.utc)
LATER = NOW + timedelta(minutes=31)
ROOT = Path("/content/drive/MyDrive")
LOGS = ROOT / "mesozoic-labs/logs"
SPECIES = "velociraptor_mongoliensis"
RUN = LOGS / SPECIES / "anatomical/ppo/example"
STAGE = RUN / "stages/01_hold"
RECEIPT = {
    "run_id": "example",
    "species": SPECIES,
    "seed": 43,
    "attempt": 1,
    "event": "training",
    "state": "training",
    "path": str(RUN),
    "stage": "hold",
    "utc": NOW.isoformat(),
    "steps": 108,
}


def land(steps=100, checkpoint=100, **overrides):
    return {
        "species": SPECIES,
        "embodiment": "anatomical",
        "stage": "hold",
        "run_id": "example",
        "seed": 43,
        "timesteps": steps,
        "written_at": NOW.isoformat(),
        "status": "training",
        "checkpoints": {"latest_periodic_timesteps": checkpoint},
        **overrides,
    }


def test_receipt_is_newer_than_evaluation_and_only_a_small_file_is_requested():
    read = Mock(return_value=land())
    result = training_health(RECEIPT, read_json=read, now=NOW)
    assert result["steps"] == 108
    assert result["checkpoint_step"] == 100
    assert result["checkpoint_files"] == "unchecked"
    assert result["progress"] == result["checkpoint"] == "fresh"
    assert result["issues"] == []
    read.assert_called_once_with(str(STAGE / "training/progress.json"))


def test_checkpoint_age_independent_of_receipt_age():
    recent = dict(RECEIPT, steps=204, utc=LATER.isoformat())
    result = training_health(recent, read_json=lambda _: land(), now=LATER)
    assert result["progress"] == "fresh"
    assert result["issues"] == ["checkpoint_stale"]
    assert result["checkpoint_utc"] == NOW.isoformat()


def test_stuck_counters_even_with_new_timestamps_and_recovery_on_advance():
    start = training_health(RECEIPT, read_json=lambda _: land(), now=NOW)
    frozen = dict(RECEIPT, utc=LATER.isoformat())
    same = land(written_at=LATER.isoformat())
    result = training_health(frozen, read_json=lambda _: same, previous=start, now=LATER)
    assert result["issues"] == ["progress_stale", "checkpoint_stale"]
    assert result["progress_utc"] == result["checkpoint_utc"] == NOW.isoformat()
    advanced = land(200, 200, written_at=LATER.isoformat())
    result = training_health(frozen, read_json=lambda _: advanced, previous=result, now=LATER)
    assert result["steps"] == 200 and result["issues"] == []


@pytest.mark.parametrize("change", [{"attempt": 2}, {"stage": "locomote"}])
def test_discard_another_attempt_or_stage(change):
    start = training_health(RECEIPT, read_json=lambda _: land(), now=NOW)
    current = dict(RECEIPT, utc=LATER.isoformat(), **change)
    row = land(written_at=LATER.isoformat(), stage=current["stage"])
    read = Mock(return_value=row)
    assert not training_health(current, read_json=read, previous=start, now=LATER)["issues"]
    if "stage" in change:
        read.assert_called_once_with(str(RUN / "stages/03_locomote/training/progress.json"))


def test_optional_evaluation_report_and_safe_missing_data():
    read = Mock(return_value=None)
    result = training_health(RECEIPT, read_json=read, now=NOW)
    assert result["steps"] == 108 and result["progress"] == "fresh"
    assert result["issues"] == ["checkpoint_unavailable"]
    result = training_health(RECEIPT, read_json=read, now=LATER)
    assert result["progress"] == "stale"
    assert result["checkpoint_files"] == "unchecked"


@pytest.mark.parametrize(
    "phase", [{"event": "plots"}, {"event": "verify"}, {"state": "complete"}, {"state": "screening"}]
)
def test_no_post_training_false_alarms(phase):
    read = Mock(side_effect=AssertionError("Should not need to read any progress file"))
    assert training_health(dict(RECEIPT, **phase), read_json=read, now=LATER) == {}


def test_end_of_training_even_if_the_last_receipt_has_not_synced():
    assert training_health(RECEIPT, read_json=lambda _: land(status="ended"), now=LATER) == {}


@pytest.mark.parametrize("change", [{"seed": 42}, {"stage": "locomote"}, {"run_id": "another"}, {"checkpoint": 101}])
def test_reject_inconsistent_training_evidence(change):
    row = land(**change)
    assert training_health(RECEIPT, read_json=lambda _: row)["issues"] == ["check_training_evidence"]


@pytest.mark.parametrize(
    "change",
    [{"path": "/content/secret"}, {"path": str(RUN / "../other")}, {"stage": "../../../secret"}, {"stage": "04_hold"}],
)
def test_untrusted_path_not_read_or_reported(change):
    read = Mock(side_effect=AssertionError("Read an untrusted path"))
    result = training_health(dict(RECEIPT, **change), read_json=read)
    assert result["issues"] == ["check_training_evidence"]
    assert "secret" not in json.dumps(result)


def test_inspect_synced_policy_pair_without_unpickling_or_writing(tmp_path):
    stage = tmp_path / STAGE.relative_to(ROOT)
    report = stage / "training/progress.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(land()))
    checkpoints = stage / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "stage1_100_steps.zip").write_bytes(b"policy")
    receipt = dict(RECEIPT, stage="01_hold")
    assert training_health(receipt, drive=tmp_path, now=NOW)["issues"] == ["checkpoint_incomplete"]
    norm = checkpoints / "stage1_vecnormalize_100_steps.pkl"
    norm.touch()
    assert training_health(receipt, drive=tmp_path, now=NOW)["checkpoint_files"] == "incomplete"
    norm.write_bytes(b"normalization")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = training_health(receipt, drive=tmp_path, now=NOW)
    assert result["checkpoint_files"] == "present" and not result["issues"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_reject_local_symlink_outside_drive(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "mesozoic-labs").symlink_to(tmp_path, target_is_directory=True)
    assert training_health(RECEIPT, drive=drive)["issues"] == ["check_training_evidence"]


@pytest.mark.parametrize(
    "tree", ["keuppia_levante/anatomical/ppo_screen", "marine/keuppia_levante/hold", "keuppia_levante/anatomical/ppo"]
)
def test_swimmer_requires_matching_settings_and_latest_relative_checkpoint(tmp_path, tree):
    species = "keuppia_levante"
    certifying = tree.endswith("/ppo")
    path = LOGS / tree / (RECEIPT["run_id"] if certifying else "20261010_112233_111111")
    receipt = dict(RECEIPT, species=species, path=str(path))
    if certifying:
        path = path / "stages/01_hold"
    settings = dict(species=species, seed=43, behavior="hold")
    row = dict(state="checkpoint", total_decisions=256, latest_checkpoint="checkpoints/hold-256.zip")
    read = {str(path / "progress.json"): row, str(path / "settings.json"): settings}.get
    policy = tmp_path / path.relative_to(ROOT) / row["latest_checkpoint"]
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"checkpoint")
    result = training_health(receipt, read_json=read, drive=tmp_path, now=NOW)
    assert result["checkpoint_files"] == "present" and result["steps"] == result["checkpoint_step"] == 256
    assert not result["issues"]
    row.update(behavior="locomote")
    assert training_health(receipt, read_json=read, drive=tmp_path, now=NOW)["issues"] == ["check_training_evidence"]
    row.update(behavior="hold", state="screening")
    assert training_health(receipt, read_json=read, now=LATER) == {}
    row.update(state="training", latest_checkpoint=None)
    settings["checkpoint_every"] = 0
    assert training_health(receipt, read_json=read, now=NOW)["checkpoint"] == "disabled"
    row.update(latest_checkpoint="../../private")
    assert training_health(receipt, read_json=read, now=NOW)["issues"] == ["check_training_evidence"]
    row.update(latest_checkpoint=None)
    settings.update(seed=44)
    assert training_health(receipt, read_json=read, now=NOW)["issues"] == ["check_training_evidence"]
