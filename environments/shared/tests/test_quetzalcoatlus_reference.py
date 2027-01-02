"""Check the airborne start, reference descents and glide controls."""

import json

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from environments.quetzalcoatlus_northropi.anatomical.audit import audit, strip_model
from environments.quetzalcoatlus_northropi.anatomical.env import GlideEnv
from environments.quetzalcoatlus_northropi.anatomical.glide import MODEL_PATH, WINGS, motion
from environments.quetzalcoatlus_northropi.anatomical.validate import run_trial


def test_free_flying_skeleton_and_quarter_chord_sites():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    assert mujoco.mj_getTotalmass(model) == pytest.approx(200)
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert not (model.geom_contype.any() or model.geom_conaffinity.any())
    assert model.nu == 4
    span, root, tip = 4.8, 1.4, 0.10
    centroid = span * (root + 2 * tip) / (3 * (root + tip))
    for wing, side, sign in zip(WINGS, ("l", "r"), (1, -1), strict=True):
        assert wing.area_m2 == pytest.approx(span * (root + tip) / 2)
        np.testing.assert_allclose(model.body(f"{side}_wing").pos, [0, sign * 0.2, 0])
        np.testing.assert_allclose(model.site(wing.site).pos, [0, sign * centroid, 0])
        np.testing.assert_allclose(model.joint(f"{side}_shoulder_roll").axis, [sign, 0, 0])
        np.testing.assert_allclose(model.joint(f"{side}_shoulder_pitch").axis, [0, -1, 0])


def test_three_recorded_descents_and_half_timestep():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    trial = run_trial(model)
    assert trial["passed"], trial["checks"]
    assert trial == json.loads(MODEL_PATH.with_name("validation.json").read_text(encoding="utf-8"))
    model.opt.timestep /= 2
    refined = run_trial(model)
    assert refined["passed"], refined["checks"]
    for name in ("glide", "neutral", "vacuum"):
        for sample, other in zip(trial[name]["samples"], refined[name]["samples"], strict=True):
            assert sample == pytest.approx(other, abs=0.02)
    # Semi-implicit free fall puts the centre half a step of final speed
    # below the analytic parabola. Halving the step halves this error.
    for report in (trial, refined):
        for sample in report["vacuum"]["samples"]:
            time = sample["time_s"]
            fall = 0.5 * 9.81 * time * (time + report["timestep_seconds"])
            assert sample["altitude_m"] == pytest.approx(100 - fall, abs=1e-6)
            assert sample["forward_m"] == pytest.approx(24 * time, abs=1e-6)


def test_level_start_reproduces_scripted_and_neutral_traces():
    record = json.loads(MODEL_PATH.with_name("validation.json").read_text(encoding="utf-8"))
    scores = {}
    with GlideEnv() as env:
        for command, name in ((0.0, "glide"), (-1.0, "neutral")):
            obs, _ = env.reset(seed=7, options={"bank_deg": 0})
            assert env.observation_space.contains(obs)
            scores[name] = 0.0
            for step in range(1, 81):
                obs, reward, terminated, truncated, info = env.step(np.full(2, command, dtype=np.float32))
                assert env.observation_space.contains(obs)
                assert 0 < reward <= 1
                scores[name] += reward
                assert not terminated and truncated == (step == 80)
                if step % 5 == 0:
                    sample = record[name]["samples"][step // 5]
                    assert info["forward_m"] == pytest.approx(sample["forward_m"], abs=1e-6)
                    assert info["altitude_m"] == pytest.approx(sample["altitude_m"], abs=1e-6)
            with pytest.raises(gym.error.ResetNeeded):
                env.step(np.zeros(2))
    assert scores["glide"] > scores["neutral"]


def test_seeded_bank_and_mirrored_pitch_commands():
    with GlideEnv() as env:
        first, _ = env.reset(seed=7)
        np.testing.assert_array_equal(first, env.reset(seed=7)[0])
        assert not np.array_equal(first, env.reset(seed=8)[0])
        turns = []
        for sign in (1, -1):
            env.reset(options={"bank_deg": 0})
            for _ in range(80):
                _, _, terminated, truncated, info = env.step([sign, -sign])
                if terminated or truncated:
                    break
            assert terminated and not truncated
            turns.append([env.data.time, info["forward_m"], info["altitude_m"], sign * info["lateral_m"]])
        np.testing.assert_allclose(turns[0], turns[1], atol=1e-7)
        assert turns[0][-1] < -0.1


def test_invalid_start_and_control():
    with GlideEnv() as env:
        for options in ({"bank_deg": 10}, {"bank_deg": np.nan}, {"wrong": 0}):
            with pytest.raises(ValueError):
                env.reset(options=options)
        env.reset()
        for action in ([0], [0, 1.1], [np.nan, 0]):
            with pytest.raises(ValueError, match="pitch"):
                env.step(action)


def test_default_anatomy_follows_the_wings_without_changing_the_trial():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    assert model.nskin == 6
    assert np.all(model.skin_group == 1)
    assert np.all(model.geom_group == 3)
    assert np.all(model.skin_texcoordadr >= 0)
    assert np.all(model.mat_texid[model.skin_matid, mujoco.mjtTextureRole.mjTEXROLE_RGB] >= 0)
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=100)

    def vertices():
        mujoco.mj_forward(model, data)
        mujoco.mjv_updateScene(
            model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene
        )
        return scene.skinvert.reshape(-1, 3).copy()

    rest = vertices()
    tips = [rest[:, 1].argmin(), rest[:, 1].argmax()]
    np.testing.assert_allclose(rest[tips, 1], [-5, 5], atol=1e-5)
    np.testing.assert_allclose([rest[:, 0].min(), rest[:, 0].max()], [-2.253, 3.95], atol=0.01)
    for side in ("l", "r"):
        data.joint(f"{side}_shoulder_roll").qpos[0] = 0.2
    raised = vertices()
    assert np.all(raised[tips, 2] - rest[tips, 2] > 0.90)
    np.testing.assert_allclose(raised[rest[:, 0] > 1], rest[rest[:, 0] > 1], atol=1e-5)
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    for skin in list(spec.skins):
        spec.delete(skin)
    assert run_trial(spec.compile()) == run_trial(model)


def test_animation_endpoints_and_quarter_second_samples():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    with pytest.raises(ValueError, match="frame rate"):
        motion(model, 0)
    times, poses = motion(model)
    assert poses.shape == (97, model.nq)
    np.testing.assert_allclose(poses[0], model.qpos0)
    np.testing.assert_allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1, atol=1e-12)
    data = mujoco.MjData(model)
    report = json.loads(MODEL_PATH.with_name("validation.json").read_text(encoding="utf-8"))
    for time, pose, sample in zip(times[::6], poses[::6], report["glide"]["samples"], strict=True):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        assert time == sample["time_s"]
        np.testing.assert_allclose(
            data.body("torso").subtree_com, [sample["forward_m"], 0, sample["altitude_m"]], atol=1e-6, rtol=0
        )


def test_strips_preserve_panel_area_and_first_moment():
    with pytest.raises(ValueError, match="strip"):
        strip_model(0)
    for count in (1, 4, 8):
        model, strips = strip_model(count)
        for side, wing in enumerate(WINGS):
            pieces = strips[side * count : (side + 1) * count]
            assert sum(piece.area_m2 for piece in pieces) == pytest.approx(wing.area_m2)
            moment = sum(piece.area_m2 * model.site(piece.site).pos for piece in pieces)
            np.testing.assert_allclose(moment / wing.area_m2, model.site(wing.site).pos, atol=1e-8)


def test_controller_challenges_and_sensitivity_match_report():
    report = audit()
    assert report["passed"], report["checks"]
    assert report == json.loads(MODEL_PATH.with_name("audit.json").read_text(encoding="utf-8"))
    assert report["active"][2] == report["fixed"][2]
    for fixed, active in zip(report["fixed"], report["active"], strict=True):
        if fixed["bank_deg"]:
            assert active["max_lateral_m"] < fixed["max_lateral_m"] / 10
            assert active["drop_m"] > fixed["drop_m"]
    assert report["pulse"]["active"]["peak_action"] > 0
    left, right = report["active"][0], report["active"][-1]
    assert left["end_heading_deg"] == -right["end_heading_deg"]
    assert abs(left["end_heading_deg"]) > 20  # Roll recovery alone does not control heading.
    forces = report["loads"]
    assert forces["mean_vertical_force_n"] < forces["weight_n"] < forces["peak_vertical_force_n"]
    assert forces["peak_moment_nm"]["l_incidence"] == pytest.approx(1200 * 0.08)
    cases = report["sensitivity"]
    shifts = {row["torso_com_shift_m"]: row["drop_m"] for row in cases if "torso_com_shift_m" in row}
    assert shifts[-0.01] < 0 < 10 < shifts[0.01]
    assert cases[3]["drop_m"] > 10
    assert cases[-1]["drop_m"] == pytest.approx(cases[-2]["drop_m"], abs=0.001)
