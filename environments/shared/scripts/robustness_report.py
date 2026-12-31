"""Measure the 60 cm Triceratops robot on paired Follow Direction episodes without training."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from environments.shared.paths import REPOSITORY_ROOT

DEFAULT_SUITE = REPOSITORY_ROOT / "configs" / "triceratops_horridus" / "robot" / "robustness_follow_v1.toml"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="Versioned diagnostic TOML")
    parser.add_argument("--controller", choices=("guide", "checkpoint"), required=True)
    parser.add_argument("--stage-dir", type=Path, help="Trusted Follow stage with a recorded handoff (checkpoint only)")
    parser.add_argument("--panel", default="development", choices=("development", "confirmation"))
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print coverage without scoring")
    parser.add_argument("--workers", type=int, default=1, help="Run guide conditions concurrently (default 1)")
    parser.add_argument("--out-dir", type=Path, help="New diagnostic directory outside all training runs")
    args = parser.parse_args(argv)

    from environments.shared.reporting.robustness import run_suite

    try:
        report = run_suite(
            args.suite,
            controller=args.controller,
            panel=args.panel,
            stage_dir=args.stage_dir,
            dry_run=args.dry_run,
            out_dir=args.out_dir,
            workers=args.workers,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    exposure = report["planned_exposure"]
    print(
        f"{args.controller} / {args.panel} · {len(report['seeds'])} paired seeds × "
        f"{len(report['suite']['conditions'])} conditions = {report['episodes']} episodes. "
        f"Planned stop episodes {exposure['stop_episodes']}, turn episodes {exposure['turn_episodes']}."
    )
    if not args.dry_run:
        print(f"Diagnostic only. Report saved to {args.out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
