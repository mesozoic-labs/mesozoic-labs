"""Land dashboards must describe the same physics steps as the clean camera."""

from __future__ import annotations

import csv
import shutil
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared import evaluation, plant_contract, policy_loading
from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.species_registry import env_class
from environments.shared.stage_manifest import LEGACY_STAGE_IDS

_ROBOT = ModelId("compsognathus_longipes", "robot")
_QUADRUPED = ModelId("triceratops_horridus", "robot")
_ANATOMICAL = ModelId("velociraptor_mongoliensis", "anatomical")


@pytest.fixture
def videos(monkeypatch):
    """Exercise the actual renderer on CI without a system FFmpeg."""
    clips = {}

    @contextmanager
    def writer(path, shape, fps, **kwargs):
        frames = []
        clips[Path(path).name] = SimpleNamespace(frames=frames, fps=fps, shape=shape)
        Path(path).touch()
        yield SimpleNamespace(add_image=frames.append)

    @contextmanager
    def reader(path):
        yield iter(clips[Path(path).name].frames)

    monkeypatch.setitem(sys.modules, "mediapy", SimpleNamespace(VideoWriter=writer, VideoReader=reader))
    return clips


def _record(tmp_path, monkeypatch, stage, model_id=_ROBOT, **options):
    """Run MuJoCo under a zero-action policy, with a distinct solid color per step and camera."""
    monkeypatch.setattr(policy_loading, "_ensure_sb3", lambda: {})
    monkeypatch.setattr(plant_contract, "validate_environment_plant", lambda *a, **kw: None)
    monkeypatch.setattr(plant_contract, "validate_model_plant", lambda *a, **kw: None)
    commands = []
    steps = []

    class Env(env_class(model_id)):  # type: ignore[misc,valid-type]
        def step(self, action):
            result = super().step(action)
            steps.append(result[-1])
            return result

        def render(self):
            if self._camera is None:
                self._camera = self._make_camera()
            shade = len(steps) * 30 + (100 if self._camera.azimuth == 90 else 0)
            return np.full((480, 640, 3), shade, dtype=np.uint8)

    def predict(obs, deterministic):
        commands.append(obs)
        return np.zeros(env.action_space.shape, dtype=np.float32), None

    model = SimpleNamespace(predict=predict)
    stage_id = LEGACY_STAGE_IDS.get(stage, stage)
    kwargs = load_stage_config(model_id, stage_id)["env_kwargs"]
    if stage_id == "follow_direction":
        # The second command applies to frame 2 (third step) on the 100 Hz model.
        kwargs["command_config"] = replace(kwargs["command_config"], switch_interval_s=0.02, switch_jitter_s=0)
    env = Env(render_mode="rgb_array", **kwargs)
    path, frames = evaluation.record_stage_video(
        model,
        lambda **kw: env,
        kwargs,
        stage,
        tmp_path,
        model_id=model_id,
        plant_identity=object(),
        label="selected",
        reset_seed=3042,
        max_steps=4,
        **options,
    )
    assert len(steps) == len(commands) == 4
    return Path(path), frames, steps


@pytest.mark.parametrize(
    ("stage", "model_id", "dt"), [(1, _ROBOT, 0.02), (2, _QUADRUPED, 0.02), ("follow_direction", _ANATOMICAL, 0.01)]
)
def test_dashboard_matches_the_clean_rollout(tmp_path, monkeypatch, videos, stage, model_id, dt):
    pytest.importorskip("PIL")
    monkeypatch.delenv("MESOZOIC_REPLAY_DASHBOARD", raising=False)
    path, frames, steps = _record(tmp_path, monkeypatch, stage, model_id, camera_views={"side": {"azimuth": 90}})
    clean, side, dashboard = (videos[f"{path.stem}{suffix}.mp4"] for suffix in ("", "_side", "_dashboard"))
    assert clean.fps == side.fps == dashboard.fps == 1 / dt
    assert clean.shape == side.shape == (480, 640)
    assert dashboard.shape == (656, 960)
    assert path.with_name(path.stem + "_dashboard.mp4").exists()
    assert not list(tmp_path.glob("*_stance.csv"))
    with path.with_name(path.stem + "_dashboard.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for i, (image, other, original, composed, row, info) in enumerate(
        zip(clean.frames, side.frames, frames, dashboard.frames, rows, steps, strict=True)
    ):
        assert np.all(image == 30 * (i + 1)) and np.all(other == 30 * (i + 1) + 100)
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(image, composed[:480, :640])
        assert row["stage"] == LEGACY_STAGE_IDS.get(stage, stage)
        assert row["checkpoint_role"] == "selected" and row["replay_seed"] == "3042"
        assert int(row["frame_index"]) == i and int(row["step"]) == i + 1
        assert float(row["time_s"]) == pytest.approx((i + 1) * dt)
        assert len([k for k in row if k.endswith("_floor_down")]) == (4 if model_id == _QUADRUPED else 2)
        if stage != 1:
            assert float(row["desired_speed"]) == info["desired_speed"]
            assert float(row["actual_speed"]) == info["actual_speed"]
            assert float(row["actual_heading_deg"]) == pytest.approx(np.degrees(info["actual_heading"]))
    if stage == "follow_direction":
        assert [int(row["command_event_id"]) for row in rows] == [0, 0, 1, 1]


@pytest.mark.parametrize("stage", ["hold", "recover", "locomote", "follow_direction"])
def test_clean_only_skips_annotation_work_even_with_stance_diagnostics(tmp_path, monkeypatch, videos, stage):
    from environments.shared.recovery_replay import RecoveryReplay

    monkeypatch.setattr(RecoveryReplay, "from_reset", lambda *a, **kw: pytest.fail("unneeded recovery judge"))
    monkeypatch.setenv("MESOZOIC_REPLAY_DASHBOARD", "0" if stage == "locomote" else "1")
    path, frames, _ = _record(
        tmp_path,
        monkeypatch,
        stage,
        dashboard=None if stage == "locomote" else False,
        collect_stance_diagnostics=True,
        keep_frames=False,
    )
    assert frames is None and set(videos) == {path.name}
    assert set(tmp_path.iterdir()) == {path, path.with_name(path.stem + "_stance.csv")}


def test_mismatched_frame_count_discards_partial_dashboard_only(tmp_path, monkeypatch, videos, caplog):
    pytest.importorskip("PIL")

    @contextmanager
    def truncated_reader(path):
        yield iter(videos[Path(path).name].frames[:-1])

    monkeypatch.setattr(sys.modules["mediapy"], "VideoReader", truncated_reader)
    path, frames, _ = _record(tmp_path, monkeypatch, "hold", dashboard=True)
    assert path.is_file() and len(frames) == 4
    assert not list(tmp_path.glob("*_dashboard.*"))
    assert len(videos[path.stem + "_dashboard.mp4"].frames) == 3
    assert "dashboard failed" in caplog.text


def test_dashboard_mp4_round_trip_without_floor_recorder(tmp_path, monkeypatch):
    media = pytest.importorskip("mediapy")
    if not shutil.which("ffmpeg"):
        pytest.skip("Needs the FFmpeg executable for a real encode")
    monkeypatch.setattr(evaluation, "_attach_pad_recorder", lambda *a: None)
    monkeypatch.setenv("MESOZOIC_REPLAY_DASHBOARD", "0")
    path, _, _ = _record(tmp_path, monkeypatch, "locomote", dashboard=True)
    for clip in (path, path.with_name(path.stem + "_dashboard.mp4")):
        data = clip.read_bytes()
        assert data.index(b"moov") < data.index(b"mdat"), "web playback needs the index before the media"
    clean = media.read_video(str(path))
    dashboard = media.read_video(str(path.with_name(path.stem + "_dashboard.mp4")))
    assert clean.shape == (4, 480, 640, 3)
    assert dashboard.shape == (4, 656, 960, 3)
    np.testing.assert_allclose(dashboard[:, 200, 200].astype(float), clean[:, 200, 200], atol=5)
    with path.with_name(path.stem + "_dashboard.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert not any(v for key, v in row.items() if key.endswith("_floor_down"))


def test_missing_pose_cannot_interrupt_clean_video_or_publish_a_short_csv(tmp_path, monkeypatch, videos, caplog):
    from environments.shared import stance_diagnostics

    original = stance_diagnostics.capture_stance_snapshot

    def fail_second_frame(env, info, step, **kwargs):
        if step == 2:
            raise RuntimeError("missing pose")
        return original(env, info, step, **kwargs)

    monkeypatch.setattr(stance_diagnostics, "capture_stance_snapshot", fail_second_frame)
    path, frames, _ = _record(tmp_path, monkeypatch, "hold", dashboard=True, collect_stance_diagnostics=True)
    assert len(frames) == len(videos[path.name].frames) == 4
    assert set(tmp_path.iterdir()) == {path}
    assert "missing pose" in caplog.text
