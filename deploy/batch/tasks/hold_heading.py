"""Judge archived Hold policies on chosen resets at all six headings, with scaled commands.

Parameters are ``scale`` (command multiplier after clipping, default 1) and
``reset_start`` (first of the consecutive reset seeds, default 3042).
"""

import multiprocessing

import torch

from deploy.batch.tasks import main
from deploy.batch.tasks.archived_hold import HoldProtocol, number, require, reset_seed
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG, evaluate_stance_heading_gate
from environments.shared.file_io import atomic_write_json

BLOCK = 5  # Resets per worker call. Small blocks keep all CPUs busy.

# Fork hands the loaded policies to the pool without pickling closures.
hold = None
policies: list = []


def _replay(args):
    index, *panel = args
    return hold.replay(policies[index], *panel)


def _controls(index):
    hold.verify_controls(policies[index])


def judge(cells, seeds):
    return evaluate_stance_heading_gate(
        cells,
        hold.gate,
        horizon=hold.horizon,
        seeds=seeds,
        control_dt=hold.dt,
        statue_by_heading=dict.fromkeys(HEADING_GRID_DEG),
    )


def run(request):
    global hold
    torch.set_num_threads(1)
    settings = request.settings(scale=1.0, reset_start=3042)
    scale = number(settings["scale"], 0, 1, "scale")
    start = reset_seed(settings["reset_start"])
    require(request.behavior == "hold", "This task judges Hold")
    hold = HoldProtocol(request.species)
    print(f"Verified {hold.model} Hold task {hold.task['task_sha256']}", flush=True)
    if request.check:
        return
    require(request.runs, "Choose at least one published Hold run")
    policies[:] = [hold.load(source.path) for source in request.runs]
    seeds = range(start, start + hold.panel)
    rows, evidence = [], []
    with multiprocessing.get_context("fork").Pool() as pool:
        pool.map(_controls, range(len(policies)), chunksize=1)
        for index, source in enumerate(request.runs):
            jobs = [
                (index, yaw, first, min(BLOCK, seeds.stop - first), scale)
                for first in seeds[::BLOCK]
                for yaw in HEADING_GRID_DEG
            ]
            cells = [cell for block in pool.imap_unordered(_replay, jobs) for cell in block]
            result = judge(cells, seeds)
            _, report = policies[index]
            rows.append(
                (
                    result.passed,
                    {
                        "clean_resets": result.n_clean_seeds,
                        "clean_episodes": result.pooled_clean,
                        "episodes": len(cells),
                        "lcb95": float(result.clean_seed_lcb),
                        "max_drift_mm": float(1000 * max(c.metrics.window_displacement_m for c in cells)),
                        "original_clean_resets": report["result"]["n_clean_seeds"],
                    },
                )
            )
            evidence.append(
                {
                    "run_id": source.run_id,
                    "clean_by_heading": {str(yaw): v.n_clean for yaw, v in result.per_heading},
                    "failures": list(result.failures),
                }
            )
            print(f"{source.run_id} clean resets {result.n_clean_seeds}/{hold.panel}", flush=True)
    request.write(rows)
    atomic_write_json(request.output / "headings.json", evidence)


if __name__ == "__main__":
    main(run, __doc__)
