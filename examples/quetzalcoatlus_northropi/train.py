"""Train a small PPO policy from source, then score the saved policy on the flight audit."""

import argparse
import json
from pathlib import Path

from .audit import compare_controls, episode
from .env import GlideEnv


def train(directory: Path, steps: int, seed: int) -> None:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    directory.mkdir(parents=True, exist_ok=False)
    # Angular changes are small compared with the initial 24 m/s forward speed.
    env = VecNormalize(DummyVecEnv([GlideEnv]), norm_reward=False)
    try:
        policy = PPO(
            "MlpPolicy",
            env,
            n_steps=800,
            batch_size=80,
            seed=seed,
            device="cpu",
            policy_kwargs={"net_arch": [32, 32], "log_std_init": -1.5},
        )
        policy.learn(total_timesteps=steps)
        policy.save(directory / "policy.zip")
        env.save(str(directory / "observation.pkl"))
        metadata = {"seed": seed, "steps": policy.num_timesteps}
        (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        env.close()


def evaluate(directory: Path) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    policy = PPO.load(directory / "policy.zip", device="cpu")
    with GlideEnv() as env:
        normalizer = VecNormalize.load(str(directory / "observation.pkl"), DummyVecEnv([lambda: env]))
        normalizer.training = False

        def predict(observation):
            action, _ = policy.predict(normalizer.normalize_obs(observation), deterministic=True)
            return action

        return {"starts": compare_controls(env, predict), "pulse": episode(env, predict, 0, disturbance=True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new run directory, or a trusted local run with --evaluate")
    parser.add_argument("--steps", type=int, default=32_000, help="training decisions in batches of 800")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true", help="score an existing run without training")
    args = parser.parse_args()
    if not args.evaluate and (args.steps <= 0 or args.steps % 800):
        parser.error("--steps must be a positive multiple of 800")
    import torch

    torch.set_num_threads(1)
    if not args.evaluate:
        train(args.directory, args.steps, args.seed)
    report = json.dumps(evaluate(args.directory), indent=2, allow_nan=False) + "\n"
    if not args.evaluate:
        (args.directory / "evaluation.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
