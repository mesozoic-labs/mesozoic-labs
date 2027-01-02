"""Train a small PPO policy from source, then score the saved policy on the flight audit."""

import argparse
import json
import sys
from pathlib import Path

from environments.shared.motion import ppo
from environments.shared.paths import training_logs_root
from environments.shared.run_tree import new_ppo_screen

from . import MODEL_ID


def _recipe() -> ppo.Recipe:
    recipe = ppo.recipe_for(MODEL_ID)
    if recipe is None:
        raise ValueError(f"Missing flight recipe for {MODEL_ID}")
    return recipe


RECIPE = _recipe()


def train(directory: Path, steps: int, seed: int) -> None:
    ppo.train(MODEL_ID, RECIPE, directory, steps, seed)


def evaluate(directory: Path) -> dict:
    return ppo.evaluate(MODEL_ID, directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", nargs="?", type=Path, help="optional new run directory, or a trusted local run with --evaluate"
    )
    parser.add_argument(
        "--steps", type=int, default=RECIPE.timesteps, help=f"training decisions in batches of {RECIPE.n_steps}"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true", help="score an existing run without training")
    args = parser.parse_args()
    if args.directory is None:
        if args.evaluate:
            parser.error("--evaluate requires a trusted run directory")
        args.directory = new_ppo_screen(MODEL_ID, training_logs_root())
    if not args.evaluate and (args.steps <= 0 or args.steps % RECIPE.n_steps):
        parser.error(f"--steps must be a positive multiple of {RECIPE.n_steps}")
    import torch

    torch.set_num_threads(1)
    if not args.evaluate:
        print(f"Run directory: {args.directory}", file=sys.stderr)
        train(args.directory, args.steps, args.seed)
    report = json.dumps(evaluate(args.directory), indent=2, allow_nan=False) + "\n"
    if not args.evaluate:
        (args.directory / "evaluation.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
