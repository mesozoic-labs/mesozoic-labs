"""Run a panel for each selected model. Never pool successes across different tasks or bodies."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from ..file_io import atomic_write_json, atomic_write_text, read_json_object, sha256_file
from ..model_id import ModelId
from ..result_bundle import refuse_output_inside_run
from ..swimmer_config import SPECIES as SWIMMERS
from .robustness import run_suite
from .robustness_suite import Suite

MarineRunner = Callable[..., dict[str, Any]]


def _run(
    suite: Suite,
    *,
    panel: str,
    root: Path | None,
    marine_runner: MarineRunner | None,
    dry_run: bool,
) -> dict[str, Any]:
    directory = suite.model_id.path(root) if root is not None else None
    if suite.model_id.species in SWIMMERS:
        if marine_runner is None:
            raise ValueError("Use python -m environments.shared.motion.robustness_report for swimming models")
        return marine_runner(suite, controller="zero", panel=panel, out_dir=directory, dry_run=dry_run)
    return run_suite(suite, controller="zero", panel=panel, out_dir=directory, dry_run=dry_run)


def _index(root: Path, reports: list[dict[str, Any]]) -> None:
    lines = [
        "# Follow Direction · zero-action controls",
        "",
        "Simulation diagnostics only. Zero action checks the simulator and scoring path. "
        "It cannot establish the robustness of a trained controller. Each row uses the model’s own criteria. "
        "A swimmer start counts once across two physics timesteps and must pass both.",
        "",
        "| Model | Movement | Simulations | Baseline survival | Baseline successes | Lowest success under stress | Stress |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    records = []
    for report in reports:
        model = ModelId.from_record(report)
        folder = model.path(root)
        summary_path = folder / "summary.json"
        summary = read_json_object(summary_path)
        if (
            not summary
            or summary["protocol_sha256"] != report["protocol_sha256"]
            or sha256_file(summary_path) != report["files"]["summary.json"]
        ):
            raise ValueError(f"Inconsistent result for {model}")
        conditions, n = summary["conditions"], summary["paired_resets"]
        worst = summary["worst_conditions"]
        count = f"{conditions[worst[0]]['successes']}/{n}" if worst else "—"
        link = (folder / "summary.md").relative_to(root).as_posix()
        label = model.species.replace("_", " ").capitalize()
        lines.append(
            f"| [{label} ({model.embodiment})]({link}) | {report['suite']['gait']} | "
            f"{report['episodes']} | {conditions['baseline']['survived']}/{n} | {conditions['baseline']['successes']}/{n} | {count} | {', '.join(worst) or '—'} |"
        )
        records.append(
            {
                **model.record(),
                "manifest_sha256": sha256_file(folder / "manifest.json"),
                "protocol_sha256": report["protocol_sha256"],
                "episodes": report["episodes"],
            }
        )
    atomic_write_text(root / "summary.md", "\n".join(lines) + "\n")
    atomic_write_json(
        root / "manifest.json",
        {
            "schema": "mesozoic.robustness-batch/v1",
            "diagnostic_only": True,
            "controller": "zero",
            "stage": reports[0]["stage"],
            "panel": reports[0]["panel"],
            "models": records,
            "episodes": sum(r["episodes"] for r in reports),
            "summary_sha256": sha256_file(root / "summary.md"),
        },
    )


def run_batch(
    suites: Sequence[Suite],
    *,
    panel: str,
    out_dir: Path | None,
    dry_run: bool = False,
    workers: int = 1,
    marine_runner: MarineRunner | None = None,
) -> list[dict[str, Any]]:
    """Preflight every model before writing. A failed batch never gets a completion manifest."""
    if not suites or len({s.model_id for s in suites}) != len(suites):
        raise ValueError("Select distinct models")
    if workers < 1:
        raise ValueError("Use a positive worker count")
    if out_dir is not None:
        refuse_output_inside_run(out_dir)
        if out_dir.exists():
            raise ValueError("Choose a new batch output directory")
    elif not dry_run:
        raise ValueError("A new --out-dir is required for replay")
    run = partial(_run, panel=panel, root=out_dir, marine_runner=marine_runner)
    plans = [run(suite, dry_run=True) for suite in suites]
    if dry_run:
        return plans
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        results = [run(suite, dry_run=False) for suite in suites]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(suites)), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(partial(run, dry_run=False), suites))
    _index(out_dir, results)
    return results
