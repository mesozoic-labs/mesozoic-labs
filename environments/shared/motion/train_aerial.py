"""Train experimental aerial PPO policies and compare them with the fixed glide.

Load only trusted local runs. Hashes detect stale or mixed checkpoints, but
neither SB3 archives nor pickled observation statistics are safe inputs from
unknown sources. Warm starts carry no performance or certification requirement.
"""

import argparse
import json
import zipfile
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from environments.shared import behaviors
from environments.shared.file_io import atomic_write_json, read_json_object, sha256_file
from environments.shared.policy_loading import PolicyLoadError, load_sb3_model, load_vecnormalize
from environments.shared.run_tree import ppo_screen_identity
from environments.shared.sb3_runtime import configure_tensorboard
from environments.shared.species_names import require_model_id

from .aerial import AerialEnv, Task
from .aerial_config import BEHAVIORS, ROLLOUT, SPECIES
from .flight_evaluation import evaluate

SCHEMA = "aerial.ppo/v1"
POLICY = "policy.zip"
STATS = "observation.pkl"


def _validate_budget(steps: object, seed: object) -> None:
    if type(steps) is not int or steps <= 0 or steps % ROLLOUT:
        raise ValueError(f"steps must be a positive multiple of {ROLLOUT}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 4294967295")


def _contract(task: Task) -> dict[str, str]:
    """Pin both species physics and the shared behavior and scoring definitions."""
    files = [
        task.model_path,
        task.model_path.parent.parent / "glide.py",
        task.model_path.parent.parent / "env.py",
        Path(behaviors.__file__),
        Path(__file__).with_name("aerial.py"),
        Path(__file__).with_name("aerial_config.py"),
        Path(__file__).with_name("aerodynamics.py"),
        Path(__file__).with_name("flight_evaluation.py"),
    ]
    return {path.name: sha256_file(path) for path in files}


def _read_run(directory: Path, *, child: Task | None = None) -> tuple[Task, dict]:
    """Check the manifest, policy tags and exact statistics before deserialization."""
    run = read_json_object(directory / "run.json")
    if not run or run.get("schema") != SCHEMA:
        raise ValueError(f"Expected an aerial PPO run in {directory}")
    if run.get("species") not in SPECIES or run.get("behavior") not in BEHAVIORS:
        raise ValueError("Invalid aerial species or behavior in run.json")
    task = Task(run["species"], run["behavior"])
    identity = ppo_screen_identity(require_model_id(task.species, "anatomical"), task.behavior)
    if any(run.get(key) != value for key, value in identity.items()):
        raise ValueError("Inconsistent aerial screen identity")
    if child and (task.species != child.species or task.behavior != child.parent):
        raise ValueError(f"Warm start for {child} requires its immediate parent for the same species")
    _validate_budget(run.get("steps"), run.get("seed"))
    if run.get("contract") != _contract(task):
        raise ValueError("The model, aerial behavior or evaluation contract has changed. Train a fresh run.")
    try:
        artifacts = {name: sha256_file(directory / name) for name in (POLICY, STATS)}
        if run.get("artifacts") != artifacts:
            raise ValueError("Checkpoint policy or observation statistics do not match run.json")
        with zipfile.ZipFile(directory / POLICY) as archive:
            data = json.loads(archive.read("data"))
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Cannot read aerial checkpoint in {directory}: {exc}") from exc
    metadata = {k: v for k, v in run.items() if k != "artifacts"}
    if not isinstance(data, dict) or data.get("aerial_run") != metadata or data.get("aerial_stats") != artifacts[STATS]:
        raise ValueError("Policy was saved with different run metadata or observation statistics")
    return task, run


def validate_parent(directory: Path, task: Task) -> None:
    """Validate a trusted adjacent warm start without loading the policy or normalizer."""
    if task.parent is None:
        raise ValueError(f"{task.behavior} has no warm-start parent")
    _read_run(directory, child=task)


@contextmanager
def _vector_env(task: Task):
    """Keep the training extra optional and limit CPU threads for this small MLP."""
    configure_tensorboard()
    try:
        import torch
        from stable_baselines3.common.vec_env import DummyVecEnv
    except ImportError as exc:
        raise ImportError("Install the train extra to run aerial PPO") from exc

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with closing(DummyVecEnv([lambda: AerialEnv(task)])) as base:
            yield base
    finally:
        torch.set_num_threads(threads)


def _load(directory: Path, base, *, training: bool):
    env = load_vecnormalize(directory / STATS, base)
    if not env.norm_obs or env.norm_reward:
        raise ValueError("Aerial PPO expects observation normalization only")
    env.training = training
    policy = load_sb3_model(directory / POLICY, algorithm="ppo", env=env, device="cpu")
    return env, policy


def train(task: Task, directory: Path, steps: int, seed: int, warm_start: Path | None = None) -> dict:
    """Run a fresh PPO stage, then reload and score its saved policy.

    Every behavior supports training from scratch. A trusted local parent run
    transfers actor and critic weights and running observation statistics.
    The optimizer, step budget and seed start fresh for the new objective.
    """
    _validate_budget(steps, seed)
    if directory.exists():
        raise FileExistsError(f"Choose a new output directory: {directory}")
    parent = None
    if warm_start is not None:
        if task.parent is None:
            raise ValueError(f"{task.behavior} has no warm-start parent")
        _, source = _read_run(warm_start, child=task)
        parent = {key: source[key] for key in ("species", "behavior", "artifacts")}
    run = {
        "schema": SCHEMA,
        **ppo_screen_identity(require_model_id(task.species, "anatomical"), task.behavior),
        "steps": steps,
        "seed": seed,
        "contract": _contract(task),
        "warm_start": parent,
    }
    with _vector_env(task) as base:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize

        if warm_start is None:
            env = VecNormalize(base, norm_reward=False)
        else:
            env, previous = _load(warm_start, base, training=True)
        policy = PPO(
            "MlpPolicy",
            env,
            n_steps=ROLLOUT,
            batch_size=80,
            seed=seed,
            device="cpu",
            policy_kwargs={"net_arch": [32, 32], "log_std_init": -1.5},
        )
        if warm_start is not None:
            policy.policy.load_state_dict(previous.policy.state_dict())
        directory.mkdir(parents=True, exist_ok=False)
        policy.learn(total_timesteps=steps)
        env.save(str(directory / STATS))
        stats = sha256_file(directory / STATS)
        # SB3 writes these JSON fields into its archive alongside the weights.
        setattr(policy, "aerial_run", run.copy())
        setattr(policy, "aerial_stats", stats)
        policy.save(directory / POLICY)
        run["artifacts"] = {POLICY: sha256_file(directory / POLICY), STATS: stats}
        atomic_write_json(directory / "run.json", run, allow_nan=False)

    report = evaluate_run(directory)
    atomic_write_json(directory / "evaluation.json", report, allow_nan=False)
    return report


def evaluate_run(directory: Path) -> dict:
    """Score a trusted local checkpoint with frozen statistics, without writing."""
    task, run = _read_run(directory)
    with _vector_env(task) as base:
        env, policy = _load(directory, base, training=False)

        def predict(observation):
            action, _ = policy.predict(env.normalize_obs(observation), deterministic=True)
            return action

        return {
            "run": run,
            "policy": evaluate(task, predict),
            "scripted": evaluate(task, lambda _: np.zeros(2, dtype=np.float32)),
        }


def verify_run(directory: Path, report: dict, *, training: bool) -> None:
    """Recheck the saved files before releasing a Colab runtime."""
    _, run = _read_run(directory)
    if report["run"] != run:
        raise ValueError("The evaluated run differs from the saved checkpoint")
    if training and read_json_object(directory / "evaluation.json") != report:
        raise ValueError("The saved evaluation differs from the training results")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", nargs="?", choices=SPECIES, help="required for training")
    parser.add_argument("--behavior", choices=BEHAVIORS, help="required for training")
    parser.add_argument("--steps", type=int, help=f"training decisions in multiples of {ROLLOUT} (default {ROLLOUT})")
    parser.add_argument("--seed", type=int, help="training seed (default 0)")
    parser.add_argument("--warm-start", type=Path, help="trusted local run of the preceding behavior")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="new run directory")
    mode.add_argument("--evaluate", type=Path, metavar="RUN", help="use alone to score a trusted local run")
    args = parser.parse_args(argv)
    try:
        if args.evaluate is not None:
            if any(x is not None for x in (args.species, args.behavior, args.steps, args.seed, args.warm_start)):
                parser.error("use --evaluate RUN_DIRECTORY alone")
            report = evaluate_run(args.evaluate)
        else:
            if not args.species or not args.behavior:
                parser.error("training requires a species and --behavior")
            report = train(
                Task(args.species, args.behavior),
                args.output,
                ROLLOUT if args.steps is None else args.steps,
                0 if args.seed is None else args.seed,
                args.warm_start,
            )
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError, PolicyLoadError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
