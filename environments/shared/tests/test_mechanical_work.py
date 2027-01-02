"""The shared work cost measures actuator motion without changing control or legacy rewards."""

from dataclasses import replace

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.episode_physics import animal_bodies
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.species_names import curriculum_model_ids
from environments.shared.species_registry import env_class
from environments.shared.task_fingerprint import stage_task_fingerprint

ADULT = ModelId("triceratops_horridus", "anatomical")
ROBOT = ModelId("triceratops_horridus", "robot")


@pytest.mark.parametrize("model", curriculum_model_ids(), ids=str)
def test_work_is_the_integral_of_absolute_actuator_power(model):
    options = {"randomize_body_mass_scale": (0.9, 1.1)} if model == ROBOT else {}
    cls = env_class(model)
    with cls(mechanical_work_weight=10.0, **options) as env, cls(**options) as baseline:
        powers = []
        env._substep_probe_hook = lambda: powers.append(env.data.actuator_force * env.data.actuator_velocity)
        env.reset(seed=42)
        baseline.reset(seed=42)
        # Sum the live masses independently of the reward's subtree cache.
        mass = env.model.body_mass[animal_bodies(env.model)].sum()
        reference = mass * abs(env.model.opt.gravity[2]) * env.model.key("home").qpos[2]
        for scale in (0.015, -0.02, 1.0):
            powers.clear()
            action = np.linspace(-scale, scale, env.model.nu)
            obs, reward, term, trunc, info = env.step(action)
            other, original, t2, tr2, previous = baseline.step(action)
            np.testing.assert_array_equal(obs, other)
            np.testing.assert_array_equal(env.data.ctrl, baseline.data.ctrl)
            assert (term, trunc) == (t2, tr2)
            assert "mechanical_work_j" not in previous and "reward_mechanical_work" not in previous
            assert len(powers) == env.frame_skip and np.min(powers) < 0 < np.max(powers)
            work = np.abs(powers).sum() * env.model.opt.timestep
            cost = min(10.0 * work / reference, 0.12)
            assert info["mechanical_work_j"] == pytest.approx(work)
            assert info["reward_mechanical_work"] == pytest.approx(-cost)
            assert reward == pytest.approx(original - cost)
            assert info["reward_total"] == reward


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True])
def test_invalid_weight(value):
    with pytest.raises(ValueError, match="mechanical_work_weight"):
        env_class(ADULT)(mechanical_work_weight=value)


@pytest.mark.parametrize("species", ["tyrannosaurus_rex", "compsognathus_longipes", "triceratops_horridus"])
def test_legacy_hold_and_generic_work_cannot_charge_the_same_step(species):
    with pytest.raises(ValueError, match="work_weight"):
        env_class(ModelId(species, "anatomical"))(hold_work_weight=40.0, mechanical_work_weight=1.0)


def _stand_work(config):
    return replace(config, stand_weights=dict(config.stand_weight_map(), mechanical_work_weight=10.0))


def test_stand_override_cannot_double_charge_an_existing_work_price():
    model = ModelId("compsognathus_longipes", "anatomical")
    options = load_stage_config(model, "locomote")["env_kwargs"]
    with pytest.raises(ValueError, match="work_weight"):
        env_class(model)(**dict(options, hold_work_weight=40.0, command_config=_stand_work(options["command_config"])))


@pytest.mark.parametrize("stopped", [False, True])
def test_stand_block_prices_only_a_stop_and_restores_the_cruise_weight(stopped):
    options = load_stage_config(ADULT, "locomote")["env_kwargs"]
    config = replace(options["command_config"], stop_probability=float(stopped))
    with env_class(ADULT)(**dict(options, command_config=_stand_work(config))) as env:
        env.reset(seed=42)
        assert bool(env._live_zero_command()) == stopped
        _, reward, _, _, info = env.step(np.full(env.model.nu, 0.025))
        assert (info.get("reward_mechanical_work", 0.0) < 0) == stopped
        assert info["reward_total"] == reward
        assert env.mechanical_work_weight == 0.0


def test_disabled_work_preserves_the_recorded_task_and_live_weights_are_distinct():
    identity = current_plant_identity(ADULT)
    options = load_stage_config(ADULT, "locomote")["env_kwargs"]

    def task(**kwargs):
        return stage_task_fingerprint(ADULT, "locomote", env_kwargs={**options, **kwargs}, plant_identity=identity)

    archived = task()
    assert archived == task(mechanical_work_weight=0.0)
    assert "mechanical_work_weight" not in archived["env"] and "mechanical_work" not in archived
    stand = task(command_config=_stand_work(options["command_config"]))
    live = task(mechanical_work_weight=10.0)
    assert stand["env"]["mechanical_work_weight"] == 0.0
    assert stand["mechanical_work"] == live["mechanical_work"]
    tasks = (archived, stand, live, task(mechanical_work_weight=1.0))
    assert len({record["task_sha256"] for record in tasks}) == len(tasks)
