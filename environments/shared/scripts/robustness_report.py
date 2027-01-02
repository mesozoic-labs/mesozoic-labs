"""Run paired Follow Direction diagnostics without modifying training or certification."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.reporting.robustness import run_suite
from environments.shared.reporting.robustness_batch import MarineRunner, run_batch
from environments.shared.reporting.robustness_suite import (
    DEFAULT_PROFILES,
    Suite,
    available_models,
    load_suite,
    select_conditions,
    suite_for,
)
from environments.shared.species_names import curriculum_model_ids
from environments.shared.swimmer_config import SPECIES as SWIMMERS

DEFAULT_SUITE = REPOSITORY_ROOT / "configs" / "triceratops_horridus" / "robot" / "robustness_follow_v1.toml"


def _suites(args: argparse.Namespace, marine: bool) -> list[Suite]:
    models = available_models() if marine else curriculum_model_ids()
    if args.all or args.all_land:
        selected = curriculum_model_ids() if args.all_land else models
    elif args.model_id:
        selected = tuple(ModelId(*pair) for pair in args.model_id)
    elif args.profiles is not None or args.controller == "zero":
        raise ValueError("Specify --model-id SPECIES EMBODIMENT or select all models")
    else:
        legacy = load_suite(args.suite or DEFAULT_SUITE)
        return [select_conditions(legacy, baseline_only=args.baseline_only, conditions=args.condition)]
    if len(set(selected)) != len(selected):
        raise ValueError("Choose each model once")
    for model in selected:
        if model not in models:
            raise ValueError(f"Unknown or unavailable model {model}. Use --list to see supported models")
    return [
        suite_for(model, args.profiles or DEFAULT_PROFILES, baseline_only=args.baseline_only, conditions=args.condition)
        for model in selected
    ]


def _evaluate(args: argparse.Namespace, marine_runner: MarineRunner | None) -> list[dict[str, Any]]:
    if args.workers < 1:
        raise ValueError("Use a positive worker count")
    if args.suite and args.profiles:
        raise ValueError("Choose either the original --suite or a --profiles file")
    suites = _suites(args, marine_runner is not None)
    if len(suites) > 1:
        if args.controller != "zero" or args.stage_dir or args.checkpoint:
            raise ValueError(
                "Use zero for batch controls. Evaluate one model at a time with its own guide or checkpoint"
            )
        return run_batch(
            suites,
            panel=args.panel,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
            workers=args.workers,
            marine_runner=marine_runner,
        )
    suite = suites[0]
    if suite.model_id.species in SWIMMERS:
        if marine_runner is None or args.stage_dir or args.workers != 1:
            raise ValueError("Use one worker for a single swimmer, and --checkpoint for a trusted policy archive")
        return [
            marine_runner(
                suite,
                controller=args.controller,
                panel=args.panel,
                out_dir=args.out_dir,
                checkpoint=args.checkpoint,
                dry_run=args.dry_run,
            )
        ]
    if args.checkpoint:
        raise ValueError("Land checkpoints require --stage-dir with the original handoff")
    return [
        run_suite(
            suite,
            controller=args.controller,
            panel=args.panel,
            out_dir=args.out_dir,
            stage_dir=args.stage_dir,
            dry_run=args.dry_run,
            workers=args.workers,
        )
    ]


def main(argv: Sequence[str] | None = None, *, marine_runner: MarineRunner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--model-id",
        nargs=2,
        action="append",
        metavar=("SPECIES", "EMBODIMENT"),
        help="Select a species and body. Repeat to run a batch",
    )
    selection.add_argument("--all-land", action="store_true", help="Run all registered land models")
    if marine_runner is not None:
        selection.add_argument("--all", action="store_true", help="Include all land models and both open-water models")
        parser.add_argument("--checkpoint", type=Path, help="Trusted swimming PPO archive")
    else:
        parser.set_defaults(all=False, checkpoint=None)
    selection.add_argument(
        "--suite", type=Path, help="Original Triceratops robot v1 TOML (default if no model selected)"
    )
    parser.add_argument("--list", action="store_true", help="List available models, controllers and stress conditions")
    parser.add_argument("--profiles", type=Path, help="Override the v2 profiles TOML for selected models")
    stresses = parser.add_mutually_exclusive_group()
    stresses.add_argument(
        "--baseline-only",
        "--no-stress",
        action="store_true",
        help="Turn off all extra stresses and keep normal evaluation settings",
    )
    stresses.add_argument(
        "--condition", action="append", default=[], help="Only run this stress and baseline. Repeatable"
    )
    parser.add_argument("--controller", choices=("guide", "zero", "checkpoint"))
    parser.add_argument("--stage-dir", type=Path, help="Trusted land Follow stage with a recorded handoff")
    parser.add_argument("--panel", default="development", choices=("development", "confirmation"))
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and show the panel without scoring")
    parser.add_argument(
        "--workers", type=int, default=1, help="Parallel models in a batch, or conditions for one fixed land control"
    )
    parser.add_argument("--out-dir", type=Path, help="New diagnostic directory outside all training runs")
    args = parser.parse_args(argv)
    try:
        if args.list:
            for model in available_models() if marine_runner else curriculum_model_ids():
                suite = suite_for(model, args.profiles or DEFAULT_PROFILES)
                print(
                    f"{model.species} {model.embodiment} · {suite.raw['gait']} · "
                    f"{', '.join(suite.raw['controllers'])} · {', '.join(suite.conditions)}"
                )
            return 0
        if args.controller is None:
            parser.error("Choose --controller zero, guide or checkpoint")
        reports = _evaluate(args, marine_runner)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    for report in reports:
        exposure = report.get("planned_exposure")
        details = (
            f"Planned stop episodes {exposure['stop_episodes']}, turn episodes {exposure['turn_episodes']}."
            if exposure
            else "Each start runs at 2 ms and 1 ms."
        )
        print(
            f"{report['species']} {report['embodiment']} · {args.controller} / {args.panel} · "
            f"{len(report['seeds'])} seeds · {', '.join(report['suite']['conditions'])} · "
            f"{report['episodes']} episodes. {details}"
        )
    if len(reports) > 1:
        print(f"{len(reports)} models · {sum(report['episodes'] for report in reports)} total simulations.")
    if not args.dry_run:
        print(f"Diagnostic only. Report saved to {args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
