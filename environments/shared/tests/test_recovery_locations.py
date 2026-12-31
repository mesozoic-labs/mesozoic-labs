"""Check diagnostic push points against MuJoCo on every land plant."""

import mujoco
import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.recovery_locations import LOCATIONS, LocationPush
from environments.shared.species_names import model_ids
from environments.shared.species_registry import env_class

_ROBOT = ModelId("compsognathus_longipes", "robot")
# Measured from the trunk collision envelopes. A change of body, sign,
# length scale or accidental inclusion of a limb should be visible here.
_LEVERS_M = {
    ModelId("velociraptor_mongoliensis", "anatomical"): 0.113760,
    ModelId("tyrannosaurus_rex", "anatomical"): 0.170767,
    ModelId("brachiosaurus_altithorax", "anatomical"): 0.496539,
    ModelId("dibothrosuchus_elaphros", "anatomical"): 0.120643,
    ModelId("compsognathus_longipes", "anatomical"): 0.049724,
    _ROBOT: 0.032773,
    ModelId("allosaurus_fragilis", "anatomical"): 0.448258,
    ModelId("triceratops_horridus", "anatomical"): 0.648002,
    ModelId("triceratops_horridus", "robot"): 0.115830,
}


def _env(model_id):
    # Shorten the wait for a real scheduled pulse, preserving multiple
    # control ticks so the first substep of a subsequent tick is checked.
    kwargs = dict(
        load_stage_config(model_id, "recover")["env_kwargs"],
        perturbation_interval=0.10,
        perturbation_jitter=0.0,
        perturbation_duration=0.04,
    )
    return env_class(model_id)(**kwargs)


@pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)
def test_center_is_the_native_rollout_through_a_pulse(model_id):
    with _env(model_id) as env, _env(model_id) as direct:
        env.reset(seed=3042)
        direct.reset(seed=3042)
        probe = LocationPush(env, "center")
        action = np.zeros(env.action_space.shape)
        np.testing.assert_array_equal(probe.offset_m, np.zeros(3))
        for _ in range(env._push_schedule_starts[0] + env._push_duration_steps + 1):
            np.testing.assert_equal(probe.step(action), direct.step(action))
            np.testing.assert_array_equal(env.data.qpos, direct.data.qpos)
            np.testing.assert_array_equal(env.data.qvel, direct.data.qvel)
            np.testing.assert_array_equal(env.data.xfrc_applied, direct.data.xfrc_applied)
            np.testing.assert_array_equal(probe.origin_m, direct.data.xipos[direct._push_root_body])
            np.testing.assert_array_equal(probe.torque_nm, np.zeros(3))
        assert "_substep_probe_hook" not in vars(env)


@pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)
@pytest.mark.parametrize("location,sign", [("forward_torso", 1), ("rear_torso", -1)])
def test_every_substep_matches_a_point_force_in_generalized_coordinates(model_id, location, sign):
    with _env(model_id) as env:
        model, data = env.model, env.data
        body = env._push_root_body
        if model_id == _ROBOT:
            # Exercise a nontrivial weld rotation in addition to the core's
            # normal translation. The center test uses the unmodified robot.
            mujoco.mju_axisAngle2Quat(model.body_quat[body], np.array([0.0, 0.0, 1.0]), 0.27)
        env.reset(seed=3042)
        probe = LocationPush(env, location)
        assert probe.body_name == model.body(body).name
        np.testing.assert_allclose(probe.offset_m, [sign * _LEVERS_M[model_id], 0, 0], atol=1e-6)
        samples = []
        starts = env._push_schedule_starts.copy()
        directions = env._push_schedule_directions.copy()
        expected_force = np.zeros(3)

        def recorder():
            force = data.xfrc_applied[body, :3]
            torque = data.xfrc_applied[body, 3:]
            np.testing.assert_array_equal(force, expected_force)
            point = data.xipos[body] + data.xmat[body].reshape(3, 3) @ probe.offset_m
            at_point, at_com = np.zeros(model.nv), np.zeros(model.nv)
            mujoco.mj_applyFT(model, data, force, np.zeros(3), point, body, at_point)
            mujoco.mj_applyFT(model, data, force, torque, data.xipos[body], body, at_com)
            np.testing.assert_allclose(at_com, at_point, atol=1e-10, rtol=1e-12)
            samples.append((point, torque.copy()))

        env._substep_probe_hook = recorder
        action = np.zeros(env.action_space.shape)
        stop = starts[0] + env._push_duration_steps
        for step in range(stop + 1):
            active = starts[0] <= step < stop
            expected_force[:2] = directions[0] * np.float32(env._push_force_n) if active else 0.0
            probe.step(action)
            assert env._substep_probe_hook is recorder
            assert len(samples) == (step + 1) * env.frame_skip
            np.testing.assert_array_equal(probe.origin_m, samples[-1][0])
            np.testing.assert_array_equal(probe.torque_nm, samples[-1][1])
            assert bool(probe.torque_nm.any()) == active
            assert not data.xfrc_applied[:, 3:].any()
        assert not data.xfrc_applied.any()
        np.testing.assert_array_equal(env._push_schedule_starts, starts)
        np.testing.assert_array_equal(env._push_schedule_directions, directions)


def test_restores_existing_torque_and_probe_even_on_error():
    with _env(_ROBOT) as env:
        env.reset(seed=3042)
        probe = LocationPush(env, "rear_torso")
        action = np.zeros(env.action_space.shape)
        for _ in range(env._push_schedule_starts[0]):
            probe.step(action)
        torque = env.data.xfrc_applied[env._push_root_body, 3:]
        original = np.array([0.002, 0.0, 0.003])
        torque[:] = original
        probe.step(action)
        assert "_substep_probe_hook" not in vars(env)
        np.testing.assert_array_equal(torque, original)

        def broken():
            arm = env.data.xmat[env._push_root_body].reshape(3, 3) @ probe.offset_m
            force = env.data.xfrc_applied[env._push_root_body, :3]
            np.testing.assert_allclose(torque, original + np.cross(arm, force))
            raise RuntimeError("recorder failure")

        env._substep_probe_hook = broken
        with pytest.raises(RuntimeError, match="recorder failure"):
            probe.step(action)
        assert env._substep_probe_hook is broken
        np.testing.assert_array_equal(torque, original)


def test_refuse_uninitialized_or_unknown_locations():
    assert LOCATIONS == ("center", "forward_torso", "rear_torso")
    with _env(_ROBOT) as env:
        with pytest.raises(ValueError, match="Reset"):
            LocationPush(env, "center")
        env.reset(seed=3042)
        with pytest.raises(ValueError, match="Unknown Recover"):
            LocationPush(env, "tail")
        env.model.geom_contype[env.model.geom("core_envelope").id] = 0
        with pytest.raises(ValueError, match="No torso collision"):
            LocationPush(env, "rear_torso")
