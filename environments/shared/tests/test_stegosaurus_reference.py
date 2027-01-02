"""Check the proportions, the committed files and the measured motion of the free-standing animal."""

import json

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from environments.stegosaurus_stenops.anatomical import MODEL_ID
from environments.stegosaurus_stenops.anatomical.axial import ROOT_HEIGHT
from environments.stegosaurus_stenops.anatomical.build import MODEL_PATH, write_model
from environments.stegosaurus_stenops.anatomical.env import DECISION_S, MAX_STEPS
from environments.stegosaurus_stenops.anatomical.validate import FEET, FloorProbe, run_validation, touchdowns
from environments.stegosaurus_stenops.anatomical.walk import WalkController


def test_published_model_matches_builder(tmp_path):
    write_model(tmp_path)
    for name in (MODEL_PATH.name, "limb_skins.xml"):
        assert (tmp_path / name).read_bytes() == MODEL_PATH.with_name(name).read_bytes()


def test_specimen_geometry_and_distinct_footprints():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    probe = FloorProbe(model)
    length = data.site("snout").xpos[0] - data.site("tail_tip").xpos[0]
    assert 5.5 < length < 6.0
    plate_positions = [data.geom(f"plate_{i:02}").xpos for i in range(1, 20)]
    np.testing.assert_array_less(np.diff([p[0] for p in plate_positions]), 0)
    sides = np.sign([p[1] for p in plate_positions])
    np.testing.assert_array_equal(sides[:-1], -sides[1:])
    names = [model.geom(i).name for i in range(model.ngeom)]
    assert sum(name.startswith("plate_") for name in names) == 19
    assert sum(name.startswith("caudal_spike_") for name in names) == 4

    soles = {}
    for leg, geom_ids in zip(FEET, probe.soles, strict=True):
        fore = leg.endswith("f")
        proximal = np.linalg.norm(data.body(f"{leg}_upper").xpos - data.body(f"{leg}_lower").xpos)
        distal = np.linalg.norm(data.body(f"{leg}_lower").xpos - data.body(f"{leg}_foot").xpos)
        # Distances between the joint centers, which were fitted to the joint ends of the scanned bones. The bones
        # themselves have other lengths: 0.450 and 0.312 (upper arm and radius), 0.868 and 0.498 (thigh and shin).
        np.testing.assert_allclose((proximal, distal), (0.355, 0.3845) if fore else (0.767, 0.520), atol=0.001)
        # Exact plan-view bounding rectangle of the oriented sole ellipsoids in the neutral pose.
        assert np.all(model.geom_type[geom_ids] == mujoco.mjtGeom.mjGEOM_ELLIPSOID)
        axis = data.geom_xmat[geom_ids].reshape(-1, 3, 3)[:, :2, :]
        radius = np.linalg.norm(axis * model.geom_size[geom_ids, None, :], axis=-1)
        centers = data.geom_xpos[geom_ids, :2]
        soles[leg] = (centers + radius).max(axis=0) - (centers - radius).min(axis=0)
        # Length and width of the soles, an estimate from the bones of the feet with flesh and horn round them.
        np.testing.assert_allclose(soles[leg], (0.195, 0.290) if fore else (0.330, 0.297), atol=0.001)
    for side in ("l", "r"):
        fore, hind = soles[side + "f"], soles[side + "h"]
        # The fore foot is broader than long and much shorter than the hind foot.
        assert fore[1] > fore[0] and hind[0] > hind[1]
        assert 0.50 < fore[0] / hind[0] < 0.65
        assert 0.50 < np.prod(fore) / np.prod(hind) < 0.65


def test_reloading_a_planted_foot_does_not_count_a_second_step():
    load = [0.0, 0.02, 0.009, 0.012, 0.0, 0.0, 0.013]
    clearance = [0.04, -0.001, -0.001, 0.0, 0.003, 0.05, -0.001]
    np.testing.assert_array_equal(touchdowns(load, clearance), [1, 6])


def values(record, path=""):
    """Every single value of a nested record under the path of its names."""
    if isinstance(record, dict | list):
        entries = record.items() if isinstance(record, dict) else enumerate(record)
        return {name: value for key, entry in entries for name, value in values(entry, f"{path}/{key}").items()}
    return {path: record}


def test_stegosaurus_can_stand_and_repeat_a_four_beat_walk():
    result = run_validation(walk_seconds=60)
    assert result["passed"], [label for label, ok in result["checks"].items() if not ok]
    # The checks ask for two feet on the ground. Three carry the animal at every moment of the steady walk.
    assert result["walk"]["min_loaded_feet"] >= 3
    # validation.json is the record of this run, and the README quotes it. The tolerance allows for rounding on another
    # processor: noise of 1e-9 in the masses and the stiffness moves the measures of the motion by less than 1e-9.
    measured, record = values(result), json.loads(MODEL_PATH.with_name("validation.json").read_text(encoding="utf-8"))
    assert measured.keys() == values(record).keys()
    for name, value in values(record).items():
        same = value if isinstance(value, str) else pytest.approx(value, rel=1e-6, abs=1e-6)
        assert measured[name] == same, name


def test_the_animal_stays_on_its_feet_when_the_walk_stops_in_the_middle_of_a_step():
    """The trunk has to rise slowly after a stop. If it rises at once, the animal falls over after this one."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    controller = WalkController(model)
    low, high = np.moveaxis(model.jnt_range[model.dof_jntid[controller.vidx]], -1, 0)
    upright, spare = [], []
    while data.time < 12.13:
        controller.step(data, walking=data.time < 8.13)
        mujoco.mj_step(model, data)
        angles = data.qpos[controller.qidx]
        upright.append(data.body("torso").xmat[8])
        spare.append(np.minimum(angles - low, high - angles).min())
    assert np.degrees(np.arccos(min(upright))) < 4
    assert min(spare) > 0, "a joint of a leg runs past its stop"
    np.testing.assert_allclose(data.qpos[2], ROOT_HEIGHT, atol=0.005)


def test_residual_walk_matches_the_script_and_resets_the_controller():
    with gym.make(MODEL_ID.gym_id) as env:
        model = env.unwrapped.model
        baseline = mujoco.MjData(model)
        mujoco.mj_forward(model, baseline)
        controller = WalkController(model)
        first, _ = env.reset(seed=7)
        assert env.observation_space.contains(first)
        neutral = np.zeros(model.nu, dtype=np.float32)
        for step in range(MAX_STEPS):
            obs, reward, terminated, truncated, info = env.step(neutral)
            assert not terminated and truncated == (step + 1 == MAX_STEPS)
            assert env.observation_space.contains(obs) and 0 < reward <= 1
            if step == 0:
                for _ in range(round(DECISION_S / model.opt.timestep)):
                    controller.step(baseline)
                    mujoco.mj_step(model, baseline)
                np.testing.assert_array_equal(env.unwrapped.data.qpos, baseline.qpos)
        assert info["forward_m"] > 1.5
        with pytest.raises(gym.error.ResetNeeded):
            env.step(neutral)
        np.testing.assert_array_equal(env.reset(seed=7)[0], first)
        env.step(neutral)
        np.testing.assert_array_equal(env.unwrapped.data.qpos, baseline.qpos)


def test_residual_actions_move_the_joints_within_motor_limits():
    with gym.make(MODEL_ID.gym_id) as env:
        env.reset(seed=10)
        shape = env.action_space.shape
        for invalid in (np.zeros(1), np.full(shape, np.nan), np.full(shape, 1.1)):
            with pytest.raises(ValueError, match="torque corrections"):
                env.step(invalid)
        baseline = env.step(np.zeros(shape))[0]
        env.reset(seed=10)
        corrected = env.step(np.ones(shape))[0]
        assert not np.array_equal(baseline, corrected)
        low, high = env.unwrapped.model.actuator_ctrlrange.T
        ctrl = env.unwrapped.data.ctrl
        assert np.all((low <= ctrl) & (ctrl <= high))
