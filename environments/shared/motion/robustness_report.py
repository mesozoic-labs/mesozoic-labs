"""Robustness reports for land and open-water models."""

from environments.shared.scripts.robustness_report import main

from .robustness_marine import run_marine

if __name__ == "__main__":
    raise SystemExit(main(marine_runner=run_marine))
