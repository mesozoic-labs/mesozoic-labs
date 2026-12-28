"""Common options for the host commands. Only an explicit --submit spends credits."""

import argparse
import sys
from pathlib import Path

from .queue import HARDWARE, Limits, Store
from .transport import Colab


def parser(description: str, *, write: bool = True):
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    p.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/mesozoic-labs/colab")
    p.add_argument("--auth", choices=("oauth2", "adc"), default="oauth2", help="Already authenticated CLI profile")
    if write:
        p.add_argument("--submit", action="store_true", help="Allocate and run. Default is an offline preview.")
        p.add_argument("--hardware", nargs="+", choices=HARDWARE, default=HARDWARE[:3], help="Ordered preferences")
        p.add_argument("--max-sessions", type=int, default=3, help="Account-wide ceiling (1–3)")
        p.add_argument("--min-units", type=float, default=0, help="Require more than this balance to start a job")
    return p


def context(args):
    limits = Limits(tuple(args.hardware), args.max_sessions, args.min_units)
    if args.submit and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("Use an interactive terminal for Drive consent")
    return Store(args.state_dir), Colab(args.auth), limits


def run(main):
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
