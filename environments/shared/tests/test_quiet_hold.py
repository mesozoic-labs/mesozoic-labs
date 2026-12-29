"""Full-authority Hold, actuator work, experimental scales and task provenance."""

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity
from environments.shared.reporting.stance_report import _actuator_pose_mapping
from environments.shared.species_registry import env_class
from environments.shared.task_fingerprint import stage_task_fingerprint

MODELS = [ModelId(name, "anatomical") for name in ("tyrannosaurus_rex", "velociraptor_mongoliensis")]


@pytest.fixture(params=MODELS, ids=str)
def model(request):
    return request.param


def _hold(model):
    return dict(load_stage_config(model, "hold")["env_kwargs"])


def _historical(options):
    return {k: v for k, v in options.items() if k not in ("hold_command_scale", "hold_work_weight")}


def test_default_hold_preserves_controls_and_charges_exact_substep_work(model):
    options = _hold(model)
    assert options["hold_command_scale"] == 1.0
    assert options["hold_work_weight"] == 40.0
    env = env_class(model)(**options)
    unpriced = env_class(model)(**_historical(options))
    # Record independently through the existing probe slot. Include opposing
    # actuator powers, direction changes and the positive and negative halves.
    powers = []
    env._substep_probe_hook = lambda: powers.append(env.data.actuator_force * env.data.actuator_velocity)
    env.reset(seed=3042)
    unpriced.reset(seed=3042)
    rng = np.random.default_rng(7)
    max_difference = 0.0
    penalties = []
    for scale in [0.0] * 25 + [0.003, 0.01, 0.05, 0.5, 1.0]:
        powers.clear()
        action = rng.uniform(-scale, scale, size=env.model.nu)
        obs, reward, term, trunc, info = env.step(action)
        baseline, original, t2, tr2, unused = unpriced.step(action)
        assert len(powers) == env.frame_skip
        np.testing.assert_array_equal(env.data.ctrl, unpriced.data.ctrl)
        np.testing.assert_array_equal(obs, baseline)
        assert (term, trunc) == (t2, tr2)
        assert "hold_work_j" not in unused and "reward_hold_work" not in unused
        work = np.abs(powers).sum() * env.model.opt.timestep
        max_difference = max(max_difference, work - abs(np.sum(powers)) * env.model.opt.timestep)
        assert info["hold_work_j"] == pytest.approx(work)
        reference = env.model.body_subtreemass[env.pelvis_id] * 9.81 * env.model.key_qpos[env.home_keyframe_id, 2]
        expected = -info["bilateral_support_quality"] * min(40.0 * work / reference, 0.12)
        penalties.append(info["reward_hold_work"])
        assert penalties[-1] == pytest.approx(expected)
        assert reward == pytest.approx(original + expected)
        assert info["reward_total"] == reward
    assert max_difference > 1e-4
    assert -0.12 <= min(penalties) < 0
    env._invalidate_substep_aggregates()
    assert env._get_reward_info(action)[1]["hold_work_j"] == 0.0
    env.reset(seed=3042)
    assert env._get_reward_info(action)[1]["hold_work_j"] == 0.0
    env.close()
    unpriced.close()


@pytest.mark.parametrize("gain", [0.5, 0.75, 1.0])
def test_authority_matches_a_scaled_policy_except_for_raw_command_costs(model, gain):
    options = _hold(model)
    limited = env_class(model)(**{**options, "hold_command_scale": gain})
    reference = env_class(model)(**options)
    for seed in (3042, 3050):
        for env in (reference, limited):
            env.reset(seed=seed)
        last = None
        for value in (1.0, -0.5, 0.15):
            a = np.full(limited.model.nu, value)
            _, _, _, _, info = limited.step(a)
            reference.step(gain * a)
            np.testing.assert_array_equal(limited.data.ctrl, reference.data.ctrl)
            np.testing.assert_array_equal(limited.data.qpos, reference.data.qpos)
            assert info["clipped_action_abs_mean"] == pytest.approx(abs(value))
            if last is None:
                assert info["filtered_action_abs_mean"] == pytest.approx(gain)
                assert info["action_saturation"] > 0
                assert "filtered_action_delta" not in info
            else:
                assert info["action_delta"] == pytest.approx(limited.model.nu * (value - last) ** 2)
                if limited.action_filter_cutoff_hz == 0:
                    assert info["filtered_action_delta"] == pytest.approx(gain**2 * info["action_delta"])
            last = value
    mapping = _actuator_pose_mapping(limited)
    for sign, key in ((-1, "action_negative_ctrl"), (1, "action_positive_ctrl")):
        limited.reset(seed=3)
        limited.step(np.full(limited.model.nu, 2.0 * sign))
        expected = limited._scale_action(np.full(limited.model.nu, gain * sign))
        np.testing.assert_array_equal(limited.data.ctrl, expected)
        np.testing.assert_array_equal([row[key] for row in mapping], expected)
    limited.close()
    reference.close()


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("hold_work_weight", [-1, float("nan"), float("inf"), True]),
        ("hold_command_scale", [0, -1, 1.1, float("nan"), True]),
    ],
)
def test_refuse_invalid_settings(model, key, invalid):
    for bad in invalid:
        with pytest.raises(ValueError, match=key):
            env_class(model)(**{key: bad})


def test_hold_prices_work_and_experimental_scales_have_distinct_task_identities(model):
    identity = current_plant_identity(model)
    live = _hold(model)
    old = _historical(live)
    disabled = dict(old, hold_command_scale=1.0, hold_work_weight=0.0)

    def fingerprint(**kwargs):
        return stage_task_fingerprint(model, "hold", env_kwargs=kwargs, plant_identity=identity)

    assert fingerprint(**old) == fingerprint(**disabled)
    assert "quiet_hold" not in fingerprint(**old)
    assert fingerprint(**live) == fingerprint(**dict(old, hold_work_weight=40.0))
    assert "hold_command_scale" not in fingerprint(**live)["env"]
    # Neither experimental scale may resume a full-authority run or a run with a different work cost.
    hashes = {
        fingerprint(**dict(old, hold_command_scale=gain, hold_work_weight=weight))["task_sha256"]
        for gain in (1.0, 0.75, 0.5)
        for weight in (0.0, 40.0)
    }
    assert len(hashes) == 6
    for stage in ("recover", "locomote", "follow_direction"):
        opts = load_stage_config(model, stage)["env_kwargs"]
        env = env_class(model)(**opts)
        assert env.hold_work_weight == 0.0 and env.hold_command_scale == 1.0
        assert "quiet_hold" not in stage_task_fingerprint(model, stage, env_kwargs=opts, plant_identity=identity)
        env.close()
