"""Single-task PPO screens with a saved policy, observation statistics and evaluation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from environments.shared.file_io import atomic_write_json, read_json_object
from environments.shared.model_id import ModelId
from environments.shared.motion import aerial_config
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.run_tree import ppo_screen_identity
from environments.shared.species_names import model_entry
from environments.shared.species_registry import env_class


@dataclass(frozen=True)
class Recipe:
    behavior: str
    timesteps: int
    n_steps: int
    batch_size: int
    aerial: bool = False

    def budget(self, requested: int | None) -> int:
        steps = self.timesteps if requested is None else requested
        if type(steps) is not int or steps <= 0 or steps % self.n_steps:
            raise ValueError(f"Use a positive multiple of {self.n_steps} for TOTAL_TIMESTEPS, or leave it blank.")
        return steps

    def settings(self) -> dict:
        return {
            "source": "New PPO policy",
            "n_envs": 1,
            "hyperparameters": {"n_steps": self.n_steps, "batch_size": self.batch_size},
            "environment": {"behavior": self.behavior},
            "evaluation": {"checkpoint": "final policy"},
        }


def recipe_for(model_id: ModelId, behavior: str | None = None) -> Recipe | None:
    """Keep the original glide and its budget unless a named aerial task is selected."""
    workflow = model_entry(model_id)["workflow"]
    if workflow not in ("walk", "glide"):
        return None
    with (model_id.path(REPOSITORY_ROOT / "configs") / f"{workflow}.toml").open("rb") as source:
        recipe = Recipe(**tomllib.load(source))
    if recipe.n_steps < 2 or recipe.batch_size < 2 or recipe.n_steps % recipe.batch_size:
        raise ValueError(f"Invalid PPO rollout or batch size for {model_id}")
    recipe.budget(None)
    if workflow == "glide" and behavior in aerial_config.BEHAVIORS:
        return replace(
            recipe, behavior=behavior, timesteps=aerial_config.ROLLOUT, n_steps=aerial_config.ROLLOUT, aerial=True
        )
    return recipe


def make_env(model_id: ModelId, recipe: Recipe):
    """Inspect the same policy interface that will be trained."""
    if recipe.aerial:
        from .aerial import AerialEnv, Task

        return AerialEnv(Task(model_id.species, recipe.behavior))
    return env_class(model_id)()


def train(
    model_id: ModelId, recipe: Recipe, directory: Path, steps: int, seed: int, *, warm_start: Path | None = None
) -> dict | None:
    """The aerial runner already reloads, scores and saves its paired evaluation."""
    if recipe.aerial:
        from . import train_aerial
        from .aerial import Task

        return train_aerial.train(
            Task(model_id.species, recipe.behavior), directory, steps, seed, warm_start=warm_start
        )
    if warm_start is not None:
        raise ValueError("A parent policy requires a named aerial behavior")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    recipe.budget(steps)
    directory.mkdir(parents=True, exist_ok=False)
    env = VecNormalize(DummyVecEnv([env_class(model_id)]), norm_reward=False)
    try:
        policy = PPO(
            "MlpPolicy",
            env,
            n_steps=recipe.n_steps,
            batch_size=recipe.batch_size,
            seed=seed,
            device="cpu",
            policy_kwargs={"net_arch": [32, 32], "log_std_init": -1.5},
        )
        policy.learn(total_timesteps=steps)
        policy.save(directory / "policy.zip")
        env.save(str(directory / "observation.pkl"))
        metadata = {**ppo_screen_identity(model_id, recipe.behavior), "seed": seed, "steps": policy.num_timesteps}
        atomic_write_json(directory / "run.json", metadata)
    finally:
        env.close()
    return None


def _verify_identity(directory: Path, model_id: ModelId, recipe: Recipe) -> None:
    metadata = read_json_object(directory / "run.json") or {}
    if any(metadata.get(k) != v for k, v in ppo_screen_identity(model_id, recipe.behavior).items()):
        raise ValueError(f"Missing or inconsistent screen for {model_id} in {directory}")


def evaluate(model_id: ModelId, directory: Path) -> dict:
    """Score a trusted saved pair against the species' own physical task."""
    record = read_json_object(directory / "run.json") or {}
    recipe = recipe_for(model_id, record.get("behavior"))
    if recipe is None:
        raise ValueError(f"No single-task recipe for {model_id}")
    # Only the historical flight trainer saved policies without run.json.
    if (directory / "run.json").exists() or model_entry(model_id)["workflow"] != "glide":
        _verify_identity(directory, model_id, recipe)
    if recipe.aerial:
        from .train_aerial import evaluate_run

        return evaluate_run(directory)

    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from environments.shared.policy_loading import load_sb3_model

    policy = load_sb3_model(directory / "policy.zip", algorithm="ppo", device="cpu")
    with env_class(model_id)() as env:
        normalizer = VecNormalize.load(str(directory / "observation.pkl"), DummyVecEnv([lambda: env]))
        normalizer.training = False

        def predict(observation):
            action, _ = policy.predict(normalizer.normalize_obs(observation), deterministic=True)
            return action

        if model_entry(model_id)["workflow"] == "glide":
            from environments.quetzalcoatlus_northropi.anatomical.audit import compare_controls, episode

            return {"starts": compare_controls(env, predict), "pulse": episode(env, predict, 0, disturbance=True)}

        observation, _ = env.reset(seed=0)
        total = 0.0
        while True:
            observation, reward, terminated, truncated, info = env.step(predict(observation))
            total += float(reward)
            if terminated or truncated:
                return {"mean_total_reward": total, "completed": bool(truncated), **info}


def report(directory: Path, model_id: ModelId, recipe: Recipe) -> dict:
    _verify_identity(directory, model_id, recipe)
    metrics = read_json_object(directory / "evaluation.json")
    if not metrics:
        raise ValueError(f"Missing or inconsistent screen for {model_id} in {directory}")
    for name in ("policy.zip", "observation.pkl"):
        if not (directory / name).is_file():
            raise ValueError(f"Missing {name} in {directory}")
    episodes = len(metrics["starts"]) + 1 if "starts" in metrics else 1
    if recipe.aerial:
        from .train_aerial import verify_run

        verify_run(directory, metrics, training=True)
        episodes = metrics["policy"]["summary"]["trials"]
    return {
        "source": "Saved evaluation",
        "checkpoint": str(directory / "policy.zip"),
        "n_episodes": episodes,
        "metrics": metrics,
    }
