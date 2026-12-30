"""Round-trip a real SB3 policy through the Hub inference path without network access."""

import json

import numpy as np
import pytest

from environments.shared.config import build_env
from environments.shared.hub_inference import load_policy
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import attach_plant_identity, current_plant_identity
from environments.shared.policy_loading import PolicyLoadError
from environments.shared.task_fingerprint import attach_task_fingerprint, stage_task_fingerprint


@pytest.mark.parametrize(("algorithm", "stage"), [("PPO", "hold"), ("SAC", "locomote")])
def test_hub_policy_uses_the_certified_stage_and_frozen_statistics(tmp_path, algorithm, stage):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    model_id = ModelId("triceratops_horridus", "robot")
    identity = current_plant_identity(model_id)
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({**model_id.record(), "algorithm": algorithm}))
    policy = tmp_path / "best_model.zip"
    stats = tmp_path / "chosen.pkl"
    original = VecNormalize(DummyVecEnv([lambda: build_env(model_id, stage)]))
    try:
        options = dict(batch_size=8, seed=42, device="cpu", policy_kwargs={"net_arch": [8]})
        if algorithm == "PPO":
            model = PPO("MlpPolicy", original, n_steps=8, **options)
        else:
            model = SAC("MlpPolicy", original, buffer_size=8, **options)
        attach_task_fingerprint(model, stage_task_fingerprint(model_id, stage))
        attach_plant_identity(model, identity)
        attach_plant_identity(original, identity)
        original.reset()
        original.training = False
        original.seed(123)
        expected_obs = original.reset()
        expected_action, _ = model.predict(expected_obs, deterministic=True)
        model.save(policy)
        original.save(str(stats))
    finally:
        original.close()

    loaded, env = load_policy(tmp_path, stage, policy, stats)
    try:
        assert not env.training and not env.norm_reward
        env.seed(123)
        obs = env.reset()
        np.testing.assert_array_equal(obs, expected_obs)
        action, _ = loaded.predict(obs, deterministic=True)
        np.testing.assert_array_equal(action, expected_action)
        env.step(action)
    finally:
        env.close()

    other = "SAC" if algorithm == "PPO" else "PPO"
    provenance.write_text(json.dumps({**model_id.record(), "algorithm": other}))
    with pytest.raises(PolicyLoadError, match="algorithm"):
        load_policy(tmp_path, stage, policy, stats)
