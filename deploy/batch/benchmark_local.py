"""Linux-only local Hold benchmark. Each child publishes to its own in-memory bucket."""

import json
import multiprocessing
import os
import resource
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from environments.shared.file_io import atomic_write_json
from environments.shared.species_names import curriculum_species_ids

from .recipe import pack_runs


def _quick_test(folder, species, seed):
    from environments.shared.result_bundle import load_provenance, verify_artifact_manifest
    from environments.shared.result_bundle.hashing import canonical_json_sha256
    from environments.shared.run_layout import stage_file
    from environments.shared.stage_manifest import find_stage_dir

    from . import gcs, worker
    from .tests.fake_bucket import FakeBucket

    bucket = FakeBucket()
    recipe = dict(
        species=species, seed=seed, kind="quick_test", behavior="hold", checkpoint_every=50000, eval_freq=50000
    )
    tree = worker.destination(species, recipe["kind"])
    run = folder / tree / f"local-{seed}"
    key = f"{gcs.ROOT}/logs/{tree}/{run.name}/{gcs.MANIFEST}"
    try:
        worker.run(bucket, None, run_id=run.name, image="local", **recipe)
    except RuntimeError as error:
        # Only a deliberate Hold gate stop can be a measured result. A worker
        # fault after the marker was published remains an execution failure.
        if not str(error).startswith("hold failed its curriculum gate:") or key not in bucket.data:
            raise
        if json.loads(bucket.data[key])["status"] != "failed":
            raise
    manifest = verify_artifact_manifest(run)
    provenance = load_provenance(run)
    if (
        json.loads(bucket.data[key]) != manifest
        or manifest["run_id"] != run.name
        or provenance["run_id"] != run.name
        or provenance["training_seed"] != seed
        or provenance["species"] != species
    ):
        raise ValueError("Local publication mismatch")
    stage = find_stage_dir(run, "hold")
    progress = json.loads(stage_file(stage, "progress.json").read_bytes())
    recipe.update(budget=progress["budget_timesteps"], revision=provenance["repository_commit"])
    panel = stage_file(stage, "hold_heading_report.json")
    return dict(
        clean_resets=json.loads(panel.read_bytes())["result"]["n_clean_seeds"] if panel.exists() else None,
        recipe_sha256=canonical_json_sha256(recipe),
        steps=progress["timesteps"],
        execution="completed",
        publication="verified",
        science={"complete": "passed", "failed": "failed", "partial": "partial"}[manifest["status"]],
    )


def _child(folder, species, seed, worker):
    start = time.monotonic()
    for key in ("MESO_DRIVE", "GCS_BUCKET", "GOOGLE_APPLICATION_CREDENTIALS", "MESO_HOLD_RECIPES"):
        os.environ.pop(key, None)
    os.environ.update(MESOZOIC_LOGS_ROOT=str(folder), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with (folder / "worker.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
        result = worker(folder, species, seed)
    atomic_write_json(folder / "measurement.json", dict(result, seed=seed, elapsed_seconds=time.monotonic() - start))


def _rss(pids):
    """Sample resident pages of the workers and their descendants together."""
    records = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            records[int(path.parent.name)] = (int(fields[1]), int(fields[21]))
        except (OSError, IndexError, ValueError):
            continue  # A process can exit while /proc is being scanned.
    while children := {pid for pid, (parent, _) in records.items() if parent in pids} - pids:
        pids |= children
    return sum(records[i][1] for i in pids if i in records) * os.sysconf("SC_PAGE_SIZE") / 1024**2


def _cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def _measure(folder, species, seeds, worker):
    ctx = multiprocessing.get_context("spawn")
    processes = []
    peak = 0
    start, cpu = time.monotonic(), _cpu()
    try:
        for seed in seeds:
            root = folder / str(seed)
            root.mkdir(parents=True)
            child = ctx.Process(target=_child, args=(root, species, seed, worker))
            child.start()
            processes.append(child)
        while any(p.is_alive() for p in processes):
            peak = max(peak, _rss({p.pid for p in processes if p.is_alive()}))
            time.sleep(0.1)
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join()
    elapsed = time.monotonic() - start
    if any(p.exitcode for p in processes):
        raise ValueError("Incomplete benchmark. Inspect the local worker logs.")
    return dict(
        species=species,
        budget=50_000,
        machine="local",
        vm_seconds=elapsed,
        task_seconds=elapsed,
        cpu_seconds=_cpu() - cpu,
        peak_mib=peak,
        memory_mib=14000,
        timeout_seconds=(72 if len(seeds) > 1 else 36) * 3600,
        workers=[json.loads((folder / str(seed) / "measurement.json").read_bytes()) for seed in seeds],
    )


def collect(destination, species, seeds, *, worker=_quick_test):
    """Time the single-seed baselines separately so they do not contend for the same CPU."""
    if species not in curriculum_species_ids() or len(seeds) != 2 or any(not 0 <= seed < 2**32 - 1000 for seed in seeds):
        raise ValueError("Expected one land species and two legal seeds")
    pack_runs("local", seeds)
    destination = destination.resolve()
    destination.mkdir(parents=True)
    results = dict(
        singles=[_measure(destination / "single", species, [seed], worker) for seed in seeds],
        packed=_measure(destination / "packed", species, seeds, worker),
    )
    atomic_write_json(destination / "measurements.json", results)
    return results
