"""Exercise the adult's public Gym entry point and its reviewed torque-driven plant."""

import gymnasium as gym
import mujoco
import numpy as np
import pytest

import environments  # noqa: F401 - registers the model with Gymnasium
from environments.shared.config import build_env, load_stage_config
from environments.shared.floor_contact.morphology import Morphology
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.task_fingerprint import stage_task_fingerprint
from environments.triceratops_horridus.anatomical.reference.reference_walk import MODEL_PATH, ReferenceWalk

ADULT = ModelId("triceratops_horridus", "anatomical")


def test_hold_charges_absolute_substep_work_even_with_all_feet_unloaded():
    with build_env(ADULT, "hold") as env, build_env(ADULT, "hold", hold_work_weight=0.0) as unpriced:
        for instance in (env, unpriced):
            instance.reset(seed=42)
            instance.data.qpos[2] += 0.25
            mujoco.mj_forward(instance.model, instance.data)
        reference = env.body_mass * abs(env.model.opt.gravity[2]) * env.model.key("home").qpos[2]
        powers = []
        env._substep_probe_hook = lambda: powers.append(env.data.actuator_force * env.data.actuator_velocity)
        penalties = []
        for scale in (0.0, 0.01, -0.02, 1.0):
            powers.clear()
            action = scale * np.tile([-1.0, 1.0], env.model.nu // 2)
            obs, reward, terminated, truncated, info = env.step(action)
            baseline, original, term, trunc, other = unpriced.step(action)
            np.testing.assert_array_equal(obs, baseline)
            np.testing.assert_array_equal(env.data.ctrl, unpriced.data.ctrl)
            assert (terminated, truncated) == (term, trunc)
            assert "hold_work_j" not in other and "reward_hold_work" not in other
            assert not any(env._foot_contact_forces())
            assert len(powers) == env.frame_skip
            if scale:
                assert np.min(powers) < 0 < np.max(powers)
            work = np.abs(powers).sum() * env.model.opt.timestep
            expected = -min(40.0 * work / reference, 0.12)
            assert info["hold_work_j"] == pytest.approx(work)
            assert info["reward_hold_work"] == pytest.approx(expected)
            assert reward == pytest.approx(original + expected)
            assert info["reward_total"] == reward
            penalties.append(info["reward_hold_work"])
        assert penalties[0] == 0 and -0.12 < penalties[1] < 0 and penalties[-1] == -0.12
        env.reset(seed=42)
        assert env._get_reward_info(action)[1]["hold_work_j"] == 0.0


def test_work_penalty_only_changes_the_anatomical_hold_task():
    options = dict(load_stage_config(ADULT, "hold")["env_kwargs"])
    assert options.pop("hold_work_weight") == 40.0
    active = stage_task_fingerprint(ADULT, 1)
    assert active["quiet_hold"] == {"implementation": "absolute-actuator-work/v1"}
    archived = stage_task_fingerprint(ADULT, 1, env_kwargs=options)
    assert archived == stage_task_fingerprint(ADULT, 1, env_kwargs=dict(options, hold_work_weight=0.0))
    assert archived["task_sha256"] == "sha256:57340440ee6e57aadda864ad91b17fd1b2ad20e8ca82c500392de38921584656"
    assert active["task_sha256"] != archived["task_sha256"]
    for stage in ("recover", "locomote", "follow_direction"):
        assert "hold_work_weight" not in load_stage_config(ADULT, stage)["env_kwargs"]
        assert "quiet_hold" not in stage_task_fingerprint(ADULT, stage)


def test_registered_adult_replays_the_standalone_motor_commands():
    with gym.make(ADULT.gym_id, reset_noise_scale=0.0) as env:
        raw = env.unwrapped
        observation, _ = env.reset(seed=42)
        assert observation.dtype == np.float32 and observation.shape == (71,)
        assert env.action_space.shape == (26,)
        assert raw.dt == pytest.approx(0.01)
        assert raw.body_mass == pytest.approx(5936.0)
        np.testing.assert_array_equal(raw.model.key("home").qpos, raw.model.qpos0)
        standalone = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        data = mujoco.MjData(standalone)
        mujoco.mj_forward(standalone, data)
        walk = ReferenceWalk(standalone)
        for _ in range(400):
            walk.update(data)
            commands = data.ctrl.astype(np.float32)
            data.ctrl[:] = commands
            mujoco.mj_step(standalone, data, nstep=5)
            mujoco.mj_forward(standalone, data)
            obs, reward, terminated, truncated, _ = env.step(commands)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            assert not (terminated or truncated)
        # A complete gait cycle beyond startup, with all sixteen leg motors
        # running and no filter or extra feedback forces from the Gym wrapper.
        assert data.qpos[0] > 0.25
        np.testing.assert_array_equal(raw.data.qpos, data.qpos)
        np.testing.assert_array_equal(raw.data.qvel, data.qvel)
        np.testing.assert_array_equal(raw.data.ctrl, data.ctrl)


def test_torque_range_feet_and_nonpad_contact_termination():
    with gym.make(ADULT.gym_id, reset_noise_scale=0.0) as env:
        raw = env.unwrapped
        env.reset(seed=4)
        extremes = np.tile([-1.0, 1.0], raw.model.nu // 2)
        env.step(extremes)
        np.testing.assert_array_equal(raw.data.ctrl, extremes)
        np.testing.assert_array_equal(raw.data.actuator_force, extremes)
        morphology = Morphology.from_env(raw, ADULT)
        assert morphology.labels == ("fr", "fl", "rr", "rl")
        for foot in morphology.feet:
            assert len(foot.support_geoms) == 3
            assert all(raw.model.geom(i).name.endswith(("_pad_1", "_pad_2", "_pad_3")) for i in foot.support_geoms)
        # Every contact shape but the pads ends the episode when it reaches the ground.
        assert {raw.model.geom(i).name for i in raw._body_ground_geoms} == {
            *("ribcage_contact", "cervical_contact", "cranium_contact", "frill_contact", "mandibular_contact"),
            *(f"caudal_contact_{i}" for i in (1, 2, 3)),
            *(f"{side}_horn_contact" for side in ("left", "right")),
            *(
                f"{side}_{limb}_{part}"
                for side in ("left", "right")
                for limb in ("fore", "hind")
                for part in ("upper_contact", "lower_contact", "foot_mass")
            ),
        }
        raw.data.qpos[2] = 1.3  # Root inside healthy height, limbs through the plane
        mujoco.mj_forward(raw.model, raw.data)
        terminated, info = raw._is_terminated()
        assert terminated and info["termination_reason"] == "body_contact"


@pytest.mark.parametrize(("nose_down", "reason"), [(30.0, "head_contact"), (-30.0, "tail_contact")])
def test_an_episode_that_ends_on_the_head_or_the_tail_says_so(nose_down, reason):
    with gym.make(ADULT.gym_id, reset_noise_scale=0.0) as env:
        raw = env.unwrapped
        env.reset(seed=4)
        # Lifted off its feet and tipped, but inside the healthy height and tilt, so that only one end reaches the ground.
        raw.data.qpos[2] = 2.1
        mujoco.mju_axisAngle2Quat(raw.data.qpos[3:7], np.array([0.0, 1.0, 0.0]), np.radians(nose_down))
        mujoco.mj_forward(raw.model, raw.data)
        assert not raw._root_termination(raw.torso_id, "torso_height")[0]
        terminated, info = raw._is_terminated()
        assert terminated and info["termination_reason"] == reason


def test_live_command_and_nonflat_recipe_use_the_adult_ground_plane():
    with build_env(ADULT, "locomote") as env:
        env.reset(seed=3042)
        obs = env.set_direction(heading=0.2, speed=0.26)
        assert obs[-3] > 0 and obs[-1] > 0
        _, reward, terminated, _, info = env.step(np.zeros(env.model.nu))
        assert np.isfinite(reward) and not terminated
        assert info["desired_speed"] == pytest.approx(0.26)
        assert np.isfinite(info["reward_tracking"])

    from environments.shared.train_behaviors import create_behavior_env, read_recipe

    recipe = ADULT.path(REPOSITORY_ROOT / "configs") / "behaviors/sloped_terrain.toml"
    _, commands, terrain, kwargs = read_recipe(recipe, ADULT)
    with create_behavior_env(ADULT, commands=commands, terrain=terrain, run_seed=42, **kwargs) as env:
        env.reset(seed=42, options={"terrain_family": "sloped"})
        assert env.model.geom("ground").type[0] == mujoco.mjtGeom.mjGEOM_HFIELD
        _, _, terminated, _, _ = env.step(np.zeros(env.model.nu))
        assert not terminated
