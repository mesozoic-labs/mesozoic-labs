"""Paired Follow diagnostics across land morphologies. All changes are local to the evaluated plant."""

from dataclasses import replace

import numpy as np
import pytest

from environments.shared.command_tracking_panel import zero_action_predict
from environments.shared.config import load_stage_config
from environments.shared.episode_physics import animal_bodies
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting.robustness import _check_pairs
from environments.shared.reporting.robustness_physics import configure_physics, joint_zero_offsets, physics_draw
from environments.shared.reporting.robustness_rollout import roll_condition
from environments.shared.reporting.robustness_suite import plan_panel, suite_for
from environments.shared.species_names import curriculum_model_ids
from environments.shared.species_registry import env_class

TRIKE = ModelId("triceratops_horridus", "robot")
COMPY = ModelId("compsognathus_longipes", "robot")


@pytest.mark.parametrize("model", curriculum_model_ids(), ids=str)
def test_all_land_interventions_preserve_paired_resets_and_restore_the_plant(model):
    suite = suite_for(model)
    kwargs = load_stage_config(model, suite.stage)["env_kwargs"]
    draws = []
    seeds = suite.panels["development"][:2]
    poses = {}
    for name, change in suite.conditions.items():
        with env_class(model)(**kwargs) as env:
            plant = env.model
            mass, inertia, friction = plant.body_mass.copy(), plant.body_inertia.copy(), plant.geom_friction.copy()
            bodies = animal_bodies(plant)
            offsets = configure_physics(env, model, kwargs, change)
            for seed in seeds:
                env.reset(seed=seed)
                draw = physics_draw(env, change, offsets)
                draws.append(dict(draw, condition=name, seed=seed))
                assert not env.training_rollouts
                if name == "baseline":
                    poses[seed] = env.data.qpos.copy()
                    if model != TRIKE:
                        assert env.episode_physics_factors is None
                        assert env.actuation_delay_steps is None
                else:
                    np.testing.assert_array_equal(env.data.qpos, poses[seed])
                if "mass_scale" in change:
                    np.testing.assert_array_equal(plant.body_mass[bodies], mass[bodies] * change["mass_scale"])
                    np.testing.assert_array_equal(plant.body_inertia[bodies], inertia[bodies] * change["mass_scale"])
                if "friction" in change:
                    targets = np.union1d(env._static_floor_geoms(), env._randomized_friction_geoms())
                    np.testing.assert_array_equal(plant.geom_friction[targets, 0], change["friction"])
                    np.testing.assert_array_equal(plant.geom_friction[:, 1:], friction[:, 1:])
                if "delay_ms" in change:
                    assert env.actuation_delay_steps * plant.opt.timestep == pytest.approx(change["delay_ms"] / 1000)
            env._restore_episode_physics()
            np.testing.assert_array_equal(plant.body_mass, mass)
            np.testing.assert_array_equal(plant.body_inertia, inertia)
            np.testing.assert_array_equal(plant.geom_friction, friction)
    _check_pairs(suite, seeds, draws)


@pytest.mark.parametrize(
    ("model", "condition"),
    [
        (ModelId("velociraptor_mongoliensis", "anatomical"), "low_friction"),
        (ModelId("triceratops_horridus", "anatomical"), "heavier"),
        (COMPY, "slow_servo"),
        (TRIKE, "joint_zero_medium"),
    ],
)
def test_real_rollouts_report_only_supported_loads(model, condition):
    suite = suite_for(model, conditions=[condition])
    config = load_stage_config(model, suite.stage)
    plan, _ = plan_panel(suite, "development", config)
    plan = replace(plan, seeds=plan.seeds[:1], families=plan.families[:1])
    config["env_kwargs"]["max_episode_steps"] = 52 if model.embodiment == "robot" else 4
    identity = current_plant_identity(model)
    trials = [
        roll_condition(identity, config, plan, name, change, zero_action_predict(identity.action_dim))
        for name, change in suite.conditions.items()
    ]
    _check_pairs(suite, list(plan.seeds), [draws[0] for _, draws in trials])
    for (row,), _ in trials:
        if model.embodiment == "robot":
            assert row["peak_1s_rms_nm"] > 0
            assert row["peak_1s_rms_drive"]
        else:
            assert row["peak_1s_rms_nm"] is row["any_drive_near_limit_ms"] is None
        if model == TRIKE:
            assert row["peak_1s_load_ratio"] > 0
        else:
            assert row["peak_1s_load_ratio"] is row["peak_1s_drive"] is None
            assert not row["over_rating_drives"]


def test_joint_zero_offsets_are_constant_between_resets_and_mapped_to_only_actuated_channels():
    kwargs = load_stage_config(TRIKE, "follow_direction")["env_kwargs"]
    cls = env_class(TRIKE)
    with cls(**kwargs) as reference, cls(**kwargs) as shifted:
        model = shifted.model
        channels = model.jnt_qposadr[model.actuator_trnid[:, 0]] - 7
        offsets = configure_physics(shifted, TRIKE, kwargs, {"joint_zero_deg": 0.5})
        seed = 91000
        reference.reset(seed=seed)
        indicated, _ = shifted.reset(seed=seed)
        expected = joint_zero_offsets(seed, model.nu, 1.0) / 2
        np.testing.assert_array_equal(offsets, expected)
        assert np.any(expected < 0) and np.any(expected > 0)
        assert np.max(np.abs(expected)) <= np.deg2rad(0.5)
        np.testing.assert_array_equal(reference.data.qpos, shifted.data.qpos)
        # The reset actuator target can already change measured acceleration and contact forces.
        # Read the unmodified observation from the same physical state to isolate the encoder error.
        physical = cls._get_obs(shifted)
        physical[channels] -= expected
        np.testing.assert_array_equal(indicated, physical)
        np.testing.assert_array_equal(shifted.data.ctrl, reference.data.ctrl + expected)
        for value in (0, -1, 1):
            action = np.full(model.nu, value, dtype=float)
            command = np.clip(reference._scale_action(action) + expected, *model.actuator_ctrlrange.T)
            np.testing.assert_array_equal(shifted._scale_action(action), command)
            shifted.step(action)
            np.testing.assert_array_equal(offsets, expected)
        shifted.reset(seed=seed + 1)
        assert not np.array_equal(offsets, expected)
        repeated, _ = shifted.reset(seed=seed)
        np.testing.assert_array_equal(repeated, indicated)


def test_zero_calibration_is_an_exact_noop_through_the_delayed_guide():
    kwargs = load_stage_config(TRIKE, "follow_direction")["env_kwargs"]
    cls = env_class(TRIKE)
    with cls(**kwargs) as reference, cls(**kwargs) as shifted:
        offsets = configure_physics(shifted, TRIKE, kwargs, {"joint_zero_deg": 0})
        np.testing.assert_array_equal(shifted.reset(seed=91000)[0], reference.reset(seed=91000)[0])
        np.testing.assert_array_equal(offsets, 0)
        action = cls.initial_action_bias(kwargs)
        for _ in range(5):
            np.testing.assert_array_equal(shifted.step(action)[0], reference.step(action)[0])
            np.testing.assert_array_equal(shifted.data.ctrl, reference.data.ctrl)


def test_unsupported_interventions_fail_before_reset():
    kwargs = load_stage_config(COMPY, "follow_direction")["env_kwargs"]
    with env_class(COMPY)(**kwargs) as env:
        for change in ({"joint_zero_deg": 1.0}, {"payload_kg": 1.0}, {"mass_scale": 1.1, "friction": 0.4}):
            with pytest.raises(ValueError):
                configure_physics(env, COMPY, kwargs, change)
