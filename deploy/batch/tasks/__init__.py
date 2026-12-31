"""Named tasks for archived runs on Google Batch.

A launcher verifies the inputs, runs ``python -m deploy.batch.tasks.NAME REQUEST``
and publishes the output folder. A task never talks to cloud storage. See
"Run a task on archived runs" in ``deploy/batch/README.md``.
"""

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from environments.shared.file_io import atomic_write_json

RESULTS = "results.json"
METRIC = re.compile(r"[a-z][a-z0-9_]{0,62}")


@dataclass(frozen=True)
class Source:
    """One published run, already checked against its publication manifest."""

    run_id: str
    seed: int
    path: Path


@dataclass(frozen=True)
class Request:
    species: str
    behavior: str
    seeds: tuple[int, ...]
    parameters: dict
    runs: tuple[Source, ...]
    output: Path
    check: bool = False

    @classmethod
    def load(cls, path, *, check=False):
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            species=record["species"],
            behavior=record["behavior"],
            seeds=tuple(record["seeds"]),
            parameters=record["parameters"],
            runs=tuple(Source(r["run_id"], r["seed"], Path(r["path"])) for r in record["runs"]),
            output=Path(record["output"]),
            check=check,
        )

    def settings(self, **defaults):
        """Merge parameters over the defaults. A misspelled name must not be ignored."""
        unknown = self.parameters.keys() - defaults.keys()
        if unknown:
            raise ValueError(f"Unknown parameters: {', '.join(sorted(unknown))}. Use {', '.join(sorted(defaults))}.")
        return {**defaults, **self.parameters}

    def write(self, rows):
        """Write one ``(passed, metrics)`` row per run, or per seed for a task without runs."""
        if len(rows) != len(self.seeds):
            raise ValueError("Expected one result per seed")
        results = []
        for seed, (passed, metrics) in zip(self.seeds, rows, strict=True):
            for name, value in metrics.items():
                if not METRIC.fullmatch(name) or type(value) not in (bool, int, float) or not math.isfinite(value):
                    raise ValueError(f"Metric {name} must have a lowercase name and a finite number")
            if passed not in (True, False, None):
                raise ValueError("A verdict is true, false or null")
            results.append({"seed": seed, "passed": passed, "metrics": metrics})
        self.output.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.output / RESULTS, results)


def main(run, doc):
    """Command line shared by every task."""
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("request", type=Path, help="Request JSON written by the launcher")
    parser.add_argument("--check", action="store_true", help="Validate settings offline without reading any run")
    args = parser.parse_args()
    run(Request.load(args.request, check=args.check))
