"""Training draws are recorded before VecEnv resets the worker and survive resume."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.rollout_ledger import DomainRandomizationMonitor, TrainingEpisodeLedgerCallback
from environments.shared.species_registry import get_species_config
from environments.shared.train_base import make_env

pytest.importorskip("stable_baselines3")

ROBOT = ModelId("triceratops_horridus", "robot")


def _settings():
    stage = load_stage_config(ROBOT, "hold")
    stage["env_kwargs"].update(max_episode_steps=1, actuation_delay_range_s=(0.0, 0.019))
    return {1: stage}


@pytest.mark.parametrize("subprocess", [False, True])
def test_one_step_draws_match_both_workers_and_keep_old_rows(tmp_path, subprocess, monkeypatch):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    if subprocess:
        monkeypatch.setenv("MESOZOIC_ROBOT_ROLLOUTS", "0")
    path = tmp_path / "train_episodes.csv"
    path.write_text("timesteps,env,length,cause\n8,0,2,truncated\n14,1,5,terminated\n", encoding="utf-8")
    callback = TrainingEpisodeLedgerCallback(model_id=ROBOT, settle_steps=0, ledger_dir=tmp_path, flush_every_calls=1)
    assert callback.seed_prior_record(tmp_path, max_timesteps=8) == 1
    workers = [make_env(get_species_config(ROBOT), _settings(), 1, rank, training=True) for rank in range(2)]
    vec = SubprocVecEnv(workers, start_method="spawn") if subprocess else DummyVecEnv(workers)
    try:
        model = SimpleNamespace(get_env=lambda: vec, num_timesteps=8)
        vec.seed(77)
        vec.reset()
        callback.init_callback(model)
        callback.on_training_start({}, {})
        expected = []
        for _ in range(2):
            factors = vec.get_attr("episode_physics_factors")
            delays = vec.get_attr("actuation_delay_steps")
            for draw, delay in zip(factors, delays, strict=True):
                expected.append({**draw, "actuation_delay_s": delay / 1000})
            _, _, dones, infos = vec.step(np.zeros((2, vec.action_space.shape[0]), dtype=np.float32))
            assert all(dones)
            model.num_timesteps += 2
            callback.update_locals({"dones": dones, "infos": infos})
            assert callback.on_step()
        callback.on_training_end()
    finally:
        vec.close()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["domain_randomization"] == ""
    assert [row["timesteps"] for row in rows] == ["8", "10", "10", "12", "12"]
    assert [row["env"] for row in rows[1:]] == ["0", "1", "0", "1"]
    assert len({draw["friction"] for draw in expected}) == 4
    for row, draw in zip(rows[1:], expected, strict=True):
        logged = json.loads(row["domain_randomization"])
        assert set(logged) == set(draw)
        for key, value in draw.items():
            np.testing.assert_equal(logged[key], value)

    resumed = TrainingEpisodeLedgerCallback(model_id=ROBOT, settle_steps=0, ledger_dir=tmp_path, flush_every_calls=1)
    assert resumed.seed_prior_record(tmp_path, max_timesteps=10) == 3
    assert resumed.ledger.column("domain_randomization") == [row["domain_randomization"] for row in rows[:3]]


def test_evaluation_excludes_draws_and_zero_delay_is_a_measurement():
    settings = _settings()
    kwargs = settings[1]["env_kwargs"]
    for key in list(kwargs):
        if key.startswith("randomize_"):
            del kwargs[key]
    kwargs.update(actuation_delay_range_s=(0.0, 0.0))
    for training in (False, True):
        with make_env(get_species_config(ROBOT), settings, 1, 0, training=training)() as worker:
            info = worker.step(np.zeros(worker.action_space.shape))[-1]
            if training:
                assert json.loads(info["domain_randomization"]) == {"actuation_delay_s": 0.0}
            else:
                assert "domain_randomization" not in info


def test_invalid_draw_keeps_the_transition_and_warns_once(caplog):
    class Broken(get_species_config(ROBOT).env_class):
        @property
        def episode_physics_factors(self):
            return {"friction": np.nan}

    with DomainRandomizationMonitor(Broken(**_settings()[1]["env_kwargs"])) as worker:
        for _ in range(2):
            worker.reset(seed=4)
            _, reward, _, truncated, info = worker.step(np.zeros(worker.action_space.shape))
            assert truncated and np.isfinite(reward) and "domain_randomization" not in info
    assert caplog.text.count("Could not record the episode's randomization draws.") == 1


@pytest.mark.parametrize("algorithm", ["PPO", "SAC"])
def test_monitor_preserves_seeded_learning_and_feeds_the_stage_report(algorithm, tmp_path, monkeypatch):
    import stable_baselines3 as sb3

    from environments.shared import rollout_ledger
    from environments.shared.config import save_stage_config
    from environments.shared.reporting.domain_randomization import stage_randomization
    from environments.shared.train_base import create_vec_env

    config, settings = get_species_config(ROBOT), _settings()
    settings[1]["env_kwargs"]["max_episode_steps"] = 2
    save_stage_config(tmp_path, 1, settings[1], algorithm, env_class=config.env_class, model_id=ROBOT)
    monkeypatch.setenv("MESOZOIC_ROBOT_ROLLOUTS", "0")

    def train():
        vec = create_vec_env(config, settings, 1, 1, seed=58, algorithm=algorithm, training=True)
        callback = TrainingEpisodeLedgerCallback(
            model_id=ROBOT, settle_steps=0, ledger_dir=tmp_path, flush_every_calls=8
        )
        params = (
            dict(n_steps=4, batch_size=4, n_epochs=1)
            if algorithm == "PPO"
            else dict(buffer_size=64, batch_size=4, learning_starts=2)
        )
        try:
            model = getattr(sb3, algorithm)(
                "MlpPolicy", vec, policy_kwargs={"net_arch": [8]}, seed=58, device="cpu", **params
            )
            model.learn(total_timesteps=8, callback=callback)
            return [p.detach().numpy().copy() for p in model.policy.parameters()] + [
                vec.obs_rms.mean,
                vec.obs_rms.var,
                vec.ret_rms.var,
            ]
        finally:
            vec.close()

    with monkeypatch.context() as patch:
        patch.setattr(rollout_ledger, "DomainRandomizationMonitor", lambda env: env)
        expected = train()
    np.testing.assert_equal(expected, train())
    report = stage_randomization(tmp_path)
    assert report["status"] == "enabled" and not report["warnings"]
    assert report["episodes"] == report["sampled_episodes"] == 4
    assert report["observed"]["payload_kg"]["count"] == 4
    assert report["observed"]["body_mass_scale"]["count"] > 4


def test_behavior_manifest_keeps_training_and_scoring_resets_separate(tmp_path):
    from environments.shared.episode_start import mark_training_rollouts
    from environments.shared.train_behaviors import REPO_ROOT, EpisodeManifestRecorder, create_behavior_env, read_recipe

    path = tmp_path / "training_episodes.jsonl"
    recipe = ROBOT.path(REPO_ROOT / "configs") / "behaviors" / "follow_direction.toml"
    _, commands, terrain, kwargs = read_recipe(recipe, ROBOT)
    worker = create_behavior_env(ROBOT, commands=commands, terrain=terrain, run_seed=5, **kwargs)
    with EpisodeManifestRecorder(worker, path) as monitor:
        mark_training_rollouts(worker, True)
        _, info = monitor.reset(seed=711)
        assert "domain_randomization" not in info and "training_rollouts" not in info
        payload = worker.episode_physics_factors["payload_kg"]
        delay = worker.actuation_delay_steps / 1000
        mark_training_rollouts(worker, False)
        monitor.reset(seed=711)
    training, scoring = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    assert training["training_rollouts"] and not scoring["training_rollouts"]
    assert training["domain_randomization"]["payload_kg"] == payload
    assert training["domain_randomization"]["actuation_delay_s"] == delay
    assert "domain_randomization" not in scoring
    assert training["command_seed"] == scoring["command_seed"]
