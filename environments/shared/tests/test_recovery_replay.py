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
    # Only frame 1 gets a native diagnostic render. The camera area must be
    # copied verbatim, even on the next active frame with no renderer available.
    native = np.full_like(frame, 79)
    env = _arrow_env(lambda: native)
    samples = replay.trace.samples
    replay.trace.samples = samples[:2]
    replay.capture_force_frame(env)
    replay.trace.samples = samples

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
    assert rows[1]["force_arrow_rendered"] == "True" and rows[2]["force_arrow_rendered"] == "False"
    for i, rendered in enumerate(seen):
        np.testing.assert_array_equal(rendered[:480, :640], native if i == 1 else frame)
    # The world +Y direction marker appears at the top of the compass.
    assert not np.array_equal(seen[1][104, 884], seen[0][104, 884])
    assert np.array_equal(seen[3][104, 884], seen[0][104, 884])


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


def _arrow_env(render, capacity=3):
    import mujoco

    scene = mujoco.MjvScene(mujoco.MjModel.from_xml_string("<mujoco/>"), maxgeom=capacity)
    scene.ngeom = 1
    scene.geoms[0].pos[:] = [1, 2, 3]
    return SimpleNamespace(
        _renderer=SimpleNamespace(scene=scene, render=render),
        data=SimpleNamespace(xipos=np.array([[0, 0, 0], [2.0, -0.5, 0.25]])),
        _camera_distance=2.0,
        _push_root_body=1,
    )


def test_native_force_geometry_is_temporary_and_tracks_the_pushed_body():
    pytest.importorskip("PIL")
    import mujoco

    replay = _replay()
    samples = replay.trace.samples
    renders = []

    def render():
        scene = env._renderer.scene
        assert scene.ngeom == 3
        stem, arrow = scene.geoms[1], scene.geoms[2]
        assert stem.type == mujoco.mjtGeom.mjGEOM_CYLINDER
        assert arrow.type == mujoco.mjtGeom.mjGEOM_ARROW
        assert stem.category == arrow.category == mujoco.mjtCatBit.mjCAT_DECOR
        np.testing.assert_allclose(stem.pos - stem.size[2] * stem.mat[:, 2], env.data.xipos[1], atol=1e-6)
        np.testing.assert_allclose(stem.pos + stem.size[2] * stem.mat[:, 2], arrow.pos, atol=1e-6)
        np.testing.assert_allclose(arrow.mat[:, 2], [0, 1, 0], atol=1e-6)
        renders.append(arrow.pos.copy())
        return np.zeros((480, 640, 3), dtype=np.uint8)

    env = _arrow_env(render)
    for i in range(4):
        replay.trace.samples = samples[: i + 1]
        env.data.xipos[1, 0] = 2.0 + i
        before = env.data.xipos.copy()
        replay.capture_force_frame(env)
        assert env._renderer.scene.ngeom == 1
        np.testing.assert_array_equal(env._renderer.scene.geoms[0].pos, [1, 2, 3])
        np.testing.assert_array_equal(env.data.xipos, before)
    assert len(renders) == 2 and list(replay.force_arrows) == [1, 2]
    rows = replay.rows(_stance()[:4], "")
    assert rows[0]["force_origin_x_m"] is None and rows[3]["force_tip_y_m"] is None
    for i, pos in enumerate(renders, start=1):
        row = rows[i]
        assert row["force_origin_z_m"] == 0.25 < row["arrow_start_z_m"]
        assert row["force_origin_x_m"] == pytest.approx(pos[0])
        assert row["arrow_start_z_m"] == pytest.approx(pos[2])
        assert row["force_tip_z_m"] == row["arrow_start_z_m"]
        assert row["force_tip_y_m"] > row["force_origin_y_m"]


@pytest.mark.parametrize("capacity", [2, 3])
def test_native_force_render_failure_preserves_scene_and_telemetry(capacity, caplog):
    pytest.importorskip("PIL")
    replay = _replay()
    replay.trace.samples = replay.trace.samples[:2]
    attempts = []

    def fail_render():
        attempts.append(True)
        raise RuntimeError("No render context")

    env = _arrow_env(fail_render, capacity)
    replay.capture_force_frame(env)
    replay.capture_force_frame(env)
    assert len(attempts) == (1 if capacity == 3 else 0)
    assert env._renderer.scene.ngeom == 1 and not replay.force_arrows
    row = replay.rows(_stance()[:2], "")[1]
    assert row["force_y_n"] == 2 and not row["force_arrow_rendered"]
    assert caplog.text.count("MuJoCo force arrow unavailable") == 1


@pytest.mark.parametrize(("location", "lever"), [("center", 0.0), ("forward_torso", 0.03), ("rear_torso", -0.03)])
def test_diagnostic_location_anchors_force_and_records_torque_without_changing_the_clean_view(location, lever):
    pytest.importorskip("PIL")
    replay = _replay()
    replay.recovery_location = location
    replay.trace.samples.clear()
    position = np.array([2.0 + lever, -0.5, 0.25])
    torque = np.zeros(3)
    push = SimpleNamespace(
        location=location, body_name="core", offset_m=[lever, 0, 0], origin_m=position, torque_nm=torque
    )

    def render():
        stem = env._renderer.scene.geoms[1]
        np.testing.assert_allclose(stem.pos - stem.size[2] * stem.mat[:, 2], position, atol=1e-6)
        return np.zeros((480, 640, 3), dtype=np.uint8)

    env = _arrow_env(render)
    env.data.qpos = np.array([0, 0, 1.1, 1, 0, 0, 0], dtype=float)
    env.data.qvel = np.zeros(6)
    env.data.xfrc_applied = np.zeros((2, 6))
    env._quat_to_tilt = lambda q: 0.0
    env._foot_contact_forces = lambda: [5.0, 5.0]
    replay.capture(env, push)
    # The controller restores xfrc_applied torque. The actual moment survives in the last integrated sample.
    env.data.xfrc_applied[1, 1] = 2.0
    torque[2] = 2.0 * lever
    replay.capture(env, push)
    replay.capture_force_frame(env)
    # Updating mutable probe state must not alter earlier frames.
    torque[:] = 0
    position[0] += 0.1
    env.data.qpos[3:] = [1, 0, 0, 1]
    env.data.xfrc_applied[1, 1] = 0.0
    replay.capture(env, push)
    rows = replay.rows(_stance()[:3], "")
    assert rows[0]["force_origin_x_m"] == rows[1]["force_origin_x_m"] == 2.0 + lever
    assert rows[2]["force_origin_x_m"] == position[0]
    assert rows[1]["location"] == location and rows[1]["diagnostic_only"]
    assert rows[1]["offset_x_m"] == lever and rows[1]["body_name"] == "core"
    assert rows[1]["torque_z_nm"] == 2 * lever and rows[1]["torque_nm"] == 2 * abs(lever)
    assert rows[2]["root_yaw_deg"] == pytest.approx(90)
    assert rows[2]["torque_nm"] == rows[0]["root_pitch_deg"] == 0
    assert list(replay.force_arrows) == [1] and env._renderer.scene.ngeom == 1
    assert rows[1]["force_tip_x_m"] == rows[1]["force_origin_x_m"]
    assert rows[1]["force_tip_y_m"] > rows[1]["force_origin_y_m"]
    assert rows[-1]["episode_recovered"] is None
    with pytest.raises(ValueError, match="corresponding push"):
        replay.capture(env)
    replay.location_samples.pop()
    with pytest.raises(ValueError, match="out of sync"):
        replay.rows(_stance()[:3], "")


@pytest.mark.parametrize(
    ("location", "seed"),
    [(None, 14042), ("forward_torso", None), ("center", 14042), ("rear_torso", 14043), ("unknown", 14042)],
)
def test_location_clip_cannot_be_mislabeled_or_default_to_the_normal_push(tmp_path, location, seed):
    with pytest.raises(ValueError, match="location|Location"):
        record_stage_video(
            None,
            object,
            {},
            "recover",
            tmp_path,
            model_id=ModelId("compsognathus_longipes", "robot"),
            collect_stance_diagnostics=True,
            reset_seed=seed,
            recovery_location=location,
            label="selected_location_rear_torso_seed_14042",
        )


@pytest.mark.parametrize("dashboard", [True, False])
def test_location_replay_uses_matching_controller_only_after_verified_reset(tmp_path, monkeypatch, dashboard):
    from environments.shared import (
        evaluation,
        plant_contract,
        policy_loading,
        recovery_locations,
        recovery_replay,
        stance_diagnostics,
    )

    calls = []

    class Env:
        dt = 0.01
        max_episode_steps = 1

        def reset(self, seed):
            calls.append(("reset", seed))
            return None, {}

        def step(self, action):
            pytest.fail("Called the standard step outside the probe controller")

        def render(self):
            return np.zeros((480, 640, 3), dtype=np.uint8)

        def close(self):
            pass

    class Push:
        def __init__(self, env, location):
            self.location = location
            calls.append(("probe", location))

        def step(self, action):
            calls.append(("step", action))
            return None, 0.0, False, True, {}

    @contextmanager
    def writer(path, **kwargs):
        Path(path).write_bytes(b"clean")
        yield SimpleNamespace(add_image=lambda image: None)

    monkeypatch.setitem(sys.modules, "mediapy", SimpleNamespace(VideoWriter=writer))
    monkeypatch.setattr(evaluation, "_attach_pad_recorder", lambda *args: None)
    monkeypatch.setattr(stance_diagnostics, "actuator_layout", lambda env: None)
    monkeypatch.setattr(stance_diagnostics, "capture_stance_snapshot", lambda *args, **kw: {"step": 1})
    monkeypatch.setattr(policy_loading, "_ensure_sb3", lambda: {})
    monkeypatch.setattr(plant_contract, "validate_environment_plant", lambda *args, **kw: None)
    monkeypatch.setattr(plant_contract, "validate_model_plant", lambda *args, **kw: None)
    monkeypatch.setattr(recovery_locations, "LocationPush", Push)
    monkeypatch.setattr(recovery_replay, "stage_task_fingerprint", lambda *a, **kw: {"task_sha256": "testsha"})

    def run():
        return record_stage_video(
            SimpleNamespace(predict=lambda *a, **kw: (7, None)),
            lambda **kw: Env(),
            {},
            "recover",
            tmp_path,
            model_id=ModelId("compsognathus_longipes", "robot"),
            plant_identity=object(),
            collect_stance_diagnostics=True,
            recovery_location="rear_torso",
            dashboard=dashboard,
            reset_seed=14042,
            label="selected_location_rear_torso_seed_14042",
        )

    def reject(*args, **kwargs):
        raise ValueError("unverified judge")

    monkeypatch.setattr(recovery_replay, "require_gate_resolution", reject)
    with pytest.raises(ValueError, match="unverified judge"):
        run()
    assert calls == [("reset", 14042)] and not list(tmp_path.glob("*.mp4"))
    calls.clear()
    monkeypatch.setattr(
        recovery_replay,
        "require_gate_resolution",
        lambda *a, **kw: {"task_sha256": "testsha", "resolution_sha256": "judge"},
    )
    monkeypatch.setattr(
        recovery_replay,
        "validate_current_recovery_judge",
        lambda *a, **kw: (
            SimpleNamespace(
                safe_set={}, height_reference_m=1.0, thresholds=SimpleNamespace(t_recover_steps=2, dwell_steps=3)
            ),
            {},
        ),
    )
    monkeypatch.setattr(recovery_replay, "RecoveryTrace", lambda *a, **kw: _replay().trace)
    monkeypatch.setattr(RecoveryReplay, "capture", lambda self, env, push: calls.append(("capture", push.location)))
    monkeypatch.setattr(RecoveryReplay, "capture_force_frame", lambda *a: None)
    monkeypatch.setattr(
        RecoveryReplay,
        "publish",
        lambda self, *a: calls.append(("publish", self.role, self.recovery_location, self.seed)),
    )
    run()
    assert calls == [
        ("reset", 14042),
        ("probe", "rear_torso"),
        ("step", 7),
    ] + ([("capture", "rear_torso"), ("publish", "selected", "rear_torso", 14042)] if dashboard else [])
