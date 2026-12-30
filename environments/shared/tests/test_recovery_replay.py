"""A Recover replay uses its own timing, stance flags and force samples."""

from __future__ import annotations

import csv
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.evaluation import record_stage_video, replay_seed
from environments.shared.model_id import ModelId
from environments.shared.recovery_evaluation import ScheduledPush
from environments.shared.recovery_replay import RecoveryReplay
from environments.shared.recovery_telemetry import RecoveryTrace, Sample


def _replay(dt=0.01):
    # Deliberately put the first qualifying entry on the inclusive deadline.
    # [1,3) push; 3 safe; 4 breach; [5,8) uninterrupted; [8,9) late.
    env = SimpleNamespace(
        data=SimpleNamespace(qpos=[0.0, 0.0]),
        dt=dt,
        max_episode_steps=10,
        _push_schedule_starts=[1],
        _push_schedule_directions=[(0.0, 1.0)],
        _push_duration_steps=2,
        _push_force_n=2.0,
    )
    trace = RecoveryTrace(
        env,
        safe_set=dict(height_error_max_m=0.01, tilt_max_rad=0.15, planar_speed_max_mps=0.1, min_foot_force_n=0.0),
        height_reference=1.1,
        t_recover_steps=2,
        dwell_steps=3,
    )
    trace.schedule.append(ScheduledPush(8, 9, 0.0, 1.0, 2.0))
    for i in range(10):
        faults = ("speed",) if i == 4 else ()
        trace.samples.append(
            Sample(0, 0, 1.1, 0, 0.2 if faults else 0, (5.0, 0.0), faults, 0.0, 2.0 if i in (1, 2, 8) else 0.0)
        )
    return RecoveryReplay(trace, 2631, "selected")


def _stance():
    return [
        {"step": i + 1, "l_floor_down": 1.0, "r_floor_down": 0.0, "terminated": False, "truncated": i == 9}
        for i in range(10)
    ]


def test_dwell_resets_and_confirmation_follows_entry_even_on_deadline():
    rows = _replay().rows(_stance(), "")
    assert [r["phase"] for r in rows] == [
        "Waiting",
        "Pushing",
        "Pushing",
        "Holding",
        "Returning",
        "Holding",
        "Holding",
        "Recovered",
        "Unscored push",
        "Unscored push",
    ]
    assert [r["dwell_progress_steps"] for r in rows[3:8]] == [1, 0, 1, 2, 3]
    assert rows[4]["violations"] == "speed"
    assert rows[5]["entry_deadline_index"] == 5
    assert rows[6]["confirmed_pushes"] == 0
    assert rows[7]["confirmed_pushes"] == 1
    assert rows[8]["force_y_n"] == 2.0
    assert not rows[8]["scored"] and rows[8]["scored_pushes"] == 1
    assert all(r["episode_recovered"] is None for r in rows[:-1])
    assert rows[-1]["episode_recovered"] is True


def test_termination_overrides_push_success_and_cropped_video_has_no_episode_verdict():
    replay, stance = _replay(), _stance()
    stance[-1]["terminated"] = True
    last = replay.rows(stance, "tail_contact")[-1]
    assert last["termination_reason"] == "tail_contact"
    assert last["episode_recovered"] is False
    replay.trace.samples = replay.trace.samples[:6]
    assert replay.rows(stance[:6], "")[-1]["episode_recovered"] is None
    stance[5]["terminated"] = True
    assert replay.rows(stance[:6], "fall")[-1]["phase"] == "Interrupted"
    stance[1]["step"] = 1
    with pytest.raises(ValueError, match="sync"):
        replay.rows(stance[:6], "fall")


@pytest.mark.parametrize("dt", [0.01, 0.02])
def test_annotation_streams_one_frame_per_stance_row_and_keeps_the_camera_clear(tmp_path, monkeypatch, dt):
    pytest.importorskip("PIL")
    replay, stance = _replay(dt), _stance()
    # Explicitly check that the floor flags came from the stance sidecar.
    del stance[0]["l_floor_down"]
    frame = np.full((480, 640, 3), 127, dtype=np.uint8)
    seen = []

    @contextmanager
    def reader(path):
        assert path.endswith("selected.mp4")
        yield iter([frame] * len(stance))

    @contextmanager
    def writer(path, shape, fps, **kwargs):
        assert shape == (656, 960) and fps == 1 / dt
        Path(path).write_bytes(b"video")
        yield SimpleNamespace(add_image=seen.append)

    monkeypatch.setitem(sys.modules, "mediapy", SimpleNamespace(VideoReader=reader, VideoWriter=writer))
    replay.publish(tmp_path / "selected.mp4", stance, "", None)
    with (tmp_path / "selected_recovery.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(seen) == len(stance)
    assert (tmp_path / "selected_recovery.mp4").is_file()
    assert rows[0]["l_floor_down"] == ""
    assert rows[1]["l_floor_down"] == "1.0"
    assert rows[1]["replay_seed"] == "2631"
    assert float(rows[1]["time_s"]) == pytest.approx(2 * dt)
    assert rows[1]["step"] == "2" and rows[1]["frame_index"] == "1"
    np.testing.assert_array_equal(seen[1][:480, :640], frame)
    # The top-down +Y arrow points up, only while the physical force acts.
    assert not np.array_equal(seen[1][113, 884], seen[0][113, 884])
    assert np.array_equal(seen[3][113, 884], seen[0][113, 884])


@pytest.mark.parametrize("reset_seed", [None, 3042])
def test_replay_uses_own_seed_and_a_missing_judge_preserves_clean_views(tmp_path, monkeypatch, caplog, reset_seed):
    from environments.shared import evaluation, plant_contract, policy_loading, recovery_replay

    calls = []

    class Env:
        dt = 0.01
        max_episode_steps = 1

        def reset(self, seed):
            calls.append(seed)
            return None, {}

        def step(self, action):
            return None, 0.0, False, True, {}

        def render(self):
            return np.zeros((4, 4, 3), dtype=np.uint8)

        def close(self):
            pass

    @contextmanager
    def writer(path, **kwargs):
        Path(path).write_bytes(b"clean")
        yield SimpleNamespace(add_image=lambda image: None)

    monkeypatch.setitem(sys.modules, "mediapy", SimpleNamespace(VideoWriter=writer))
    monkeypatch.setattr(evaluation, "_attach_pad_recorder", lambda *args: None)
    monkeypatch.setattr(policy_loading, "_ensure_sb3", lambda: {})
    monkeypatch.setattr(plant_contract, "validate_environment_plant", lambda *args, **kw: None)
    monkeypatch.setattr(plant_contract, "validate_model_plant", lambda *args, **kw: None)
    monkeypatch.setattr(recovery_replay, "stage_task_fingerprint", lambda *a, **kw: {"task_sha256": "unused"})
    video, frames = record_stage_video(
        SimpleNamespace(predict=lambda *args, **kwargs: (None, None)),
        lambda **kw: Env(),
        {},
        "recover",
        tmp_path,
        seed=42,
        reset_seed=reset_seed,
        model_id=ModelId("compsognathus_longipes", "robot"),
        plant_identity=object(),
        collect_stance_diagnostics=True,
    )
    assert calls == [reset_seed if reset_seed is not None else replay_seed(42, "recover")]
    assert len(frames) == 1 and Path(video).read_bytes() == b"clean"
    assert "Cannot verify the replay judge" in caplog.text
    assert not list(tmp_path.glob("*_recovery.*"))


def test_reset_binds_ids_without_claiming_a_panel_verdict(tmp_path, monkeypatch):
    from environments.shared import recovery_replay
    from environments.shared.file_io import sha256_file

    def validate(resolution, *, stage_dir, expected_model_id):
        assert resolution["resolution_sha256"] == "judge"
        assert stage_dir == tmp_path and expected_model_id == model_id
        return SimpleNamespace(
            safe_set={}, height_reference_m=1.1, thresholds=SimpleNamespace(t_recover_steps=2, dwell_steps=3)
        ), {}

    model_id = ModelId("compsognathus_longipes", "robot")
    monkeypatch.setattr(recovery_replay, "stage_task_fingerprint", lambda *args, **kwargs: {"task_sha256": "task"})
    monkeypatch.setattr(
        recovery_replay,
        "require_gate_resolution",
        lambda stage_dir, current_task_sha256: {"task_sha256": current_task_sha256, "resolution_sha256": "judge"},
    )
    monkeypatch.setattr(recovery_replay, "validate_current_recovery_judge", validate)
    monkeypatch.setattr(recovery_replay, "RecoveryTrace", lambda *args, **kwargs: _replay().trace)
    model, norm = tmp_path / "policy.zip", tmp_path / "norm.pkl"
    model.write_bytes(b"policy")
    norm.write_bytes(b"stats")
    replay = RecoveryReplay.from_reset(
        None, tmp_path, model_id, {}, 3042, "selected_seed_3042", checkpoint_path=str(model), vecnorm_path=str(norm)
    )
    row = replay.rows(_stance(), "")[3]
    assert row["checkpoint_role"] == "selected" and row["replay_seed"] == 3042
    assert row["checkpoint_sha256"] == sha256_file(model)
    assert row["normalization_sha256"] == sha256_file(norm)
    assert row["task_sha256"] == "task" and row["resolution_sha256"] == "judge"
    assert row["entry_remaining_s"] == pytest.approx(0.02)


def test_ground_displacements_and_paired_touchdowns_do_not_change_the_judge():
    from dataclasses import replace

    replay, stance = _replay(), _stance()
    replay.trace.samples[0] = replace(replay.trace.samples[0], x=0.125)
    replay.trace.samples[1] = replace(replay.trace.samples[1], x=0.150)
    for i, pose in enumerate(stance):
        pose["l_floor_down"] = i >= 2
        pose["r_floor_down"] = i >= 3
    rows = replay.rows(stance, "")
    assert rows[0]["pre_push_displacement_m"] is None
    assert rows[1]["drift_x_m"] == pytest.approx(0.150)
    assert rows[1]["pre_push_displacement_m"] == pytest.approx(0.025)
    assert rows[2]["paired_touchdown"] == "both"
    del stance[0]["r_floor_down"]
    assert not any(row["paired_touchdown"] for row in replay.rows(stance, ""))
    assert rows[8]["late_push"] and not rows[8]["partial_push"]
    replay.trace.samples = replay.trace.samples[:2]
    stance[1]["terminated"] = True
    last = replay.rows(stance[:2], "fall")[-1]
    assert last["partial_push"] and not last["late_push"]
    assert last["episode_recovered"] is False


def test_missed_entry_and_interrupted_dwell_are_distinct():
    from dataclasses import replace

    replay = _replay()
    for i in (3, 4, 5):
        replay.trace.samples[i] = replace(replay.trace.samples[i], violations=("speed",))
    assert replay.rows(_stance(), "")[5]["phase"] == "Entry missed"
    replay.trace.samples[4] = replace(replay.trace.samples[4], violations=())
    assert replay.rows(_stance(), "")[5]["phase"] == "Dwell broken"


def test_camera_force_arrow_tracks_push_body_and_falls_back_to_world_inset():
    import mujoco

    from environments.shared.recovery_replay import _annotate, _timeline

    replay = _replay()
    replay.trace.samples = replay.trace.samples[:2]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    camera = mujoco.MjvGLCamera()
    camera.forward[:] = [1, 0, 0]
    camera.up[:] = [0, 0, 1]
    camera.frustum_near, camera.frustum_far = 1, 10
    camera.frustum_top, camera.frustum_bottom = 1, -1
    env = SimpleNamespace(
        _renderer=SimpleNamespace(scene=SimpleNamespace(camera=(camera, camera))),
        data=SimpleNamespace(xipos=np.array([[0, 0, 0], [2.0, 0.0, 0.25]])),
        _push_root_body=1,
    )
    replay.capture_projection(env, frame.shape)
    # Looking down +X, the +Y shove runs left from 30 px above the centre.
    assert replay.projections[1] == pytest.approx((320, 210, 248, 210))
    rows = replay.rows(_stance()[:2], "")
    rendered = _annotate(frame, rows[1], _timeline(rows), replay)
    assert rendered[210, 290, 2] == 255 and not frame.any()
    replay.projections.clear()
    camera.forward[:] = [0, 1, 0]
    env.data.xipos[1] = [0, 2, 0]
    replay.capture_projection(env, frame.shape)
    replay.capture_projection(SimpleNamespace(), frame.shape)
    assert not replay.projections
