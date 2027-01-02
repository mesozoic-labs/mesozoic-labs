"""Compare two single-seed land VMs with one two-seed VM from offline measurements."""

import argparse
import json
import math
import re
from pathlib import Path

from environments.shared.species_names import curriculum_species_ids

from .recipe import pack_runs

CAP = 9


def capacity(jobs):
    """Check one benchmark arm at a time. Include accepted work even before allocation."""
    if not isinstance(jobs, list):
        raise ValueError("Expected a job inventory")
    occupied = 0
    for job in jobs:
        state = job["state"]
        if state in {"SUCCEEDED", "FAILED", "CANCELLED", "HELD", "PAUSED"}:
            continue
        if state not in {"SUBMITTED", "ALLOCATED", "SCHEDULED", "QUEUED", "RUNNING", "DELETION_IN_PROGRESS"}:
            raise ValueError("Unconfirmed job state. Refresh the inventory before planning.")
        seeds = job["seeds"]
        if not isinstance(seeds, list) or not seeds or any(type(i) is not int or i < 0 for i in seeds):
            raise ValueError("Missing or invalid logical seeds")
        if len(seeds) > 1:
            pack_runs("benchmark", seeds)
        occupied += len(seeds)
    if occupied + 2 > CAP:
        raise ValueError(f"{occupied} occupied slots leave fewer than two under the {CAP}-seed cap")
    return dict(occupied=occupied, reserved=2, remaining=CAP - occupied - 2)


def _positive(row, key):
    value = row[key]
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive finite {key}")
    return value


def _arm(vms, width, alarms):
    workers = {}
    valid = 0
    for vm in vms:
        if len(vm["workers"]) != width:
            raise ValueError(f"Expected {width} workers on this VM")
        duration = _positive(vm, "vm_seconds")
        task = _positive(vm, "task_seconds")
        if task > duration:
            raise ValueError("Task duration exceeds VM lifetime")
        if _positive(vm, "timeout_seconds") - task < 4 * 3600:
            alarms.append("Less than four hours of task headroom")
        if _positive(vm, "peak_mib") >= _positive(vm, "memory_mib"):
            alarms.append("VM memory limit reached")
        for row in vm["workers"]:
            seed = row["seed"]
            if type(seed) is not int or seed < 0 or seed in workers:
                raise ValueError("Expected two distinct land seeds")
            digest = row["recipe_sha256"]
            if not isinstance(digest, str) or not re.fullmatch("sha256:[a-f0-9]{64}", digest):
                raise ValueError("Invalid recipe identity")
            if type(row["steps"]) is not int or row["steps"] < 0 or _positive(row, "elapsed_seconds") > task:
                raise ValueError("Invalid worker progress or elapsed time")
            if (
                row["execution"] == "completed"
                and row["publication"] == "verified"
                and row["science"] in {"passed", "failed"}
                and row["steps"] >= vm["budget"]
            ):
                valid += 1  # A published failed gate is still a measured result.
            else:
                alarms.append(f"Seed {seed} has no complete verified result")
            workers[seed] = row
    hours = sum(v["vm_seconds"] for v in vms) / 3600
    return workers, dict(
        steps_per_second={s: r["steps"] / r["elapsed_seconds"] for s, r in workers.items()},
        vm_hours=hours,
        vm_hours_per_result=hours / valid if valid else None,
        verified_results=valid,
        slowest_worker_seconds=max(r["elapsed_seconds"] for r in workers.values()),
        slowest_task_seconds=max(v["task_seconds"] for v in vms),
        cpu_seconds=sum(_positive(v, "cpu_seconds") for v in vms),
        peak_mib_per_vm=max(v["peak_mib"] for v in vms),
        minimum_margin_seconds=min(v["timeout_seconds"] - v["task_seconds"] for v in vms),
    )


def compare(data):
    """Reject incomparable deployments. Keep poor outcomes visible in the cost denominator."""
    singles, packed = data["singles"], data["packed"]
    if len(singles) != 2:
        raise ValueError("Expected two separate single-seed measurements")
    if packed["species"] not in curriculum_species_ids() or type(packed["budget"]) is not int or packed["budget"] <= 0:
        raise ValueError("Expected a land species and positive budget")
    if any((v["species"], v["budget"]) != (packed["species"], packed["budget"]) for v in singles):
        raise ValueError("Use the same land species and budget for both arms")
    if not packed["machine"] or any(
        (v["machine"], v["memory_mib"]) != (packed["machine"], packed["memory_mib"]) for v in singles
    ):
        raise ValueError("Use the same machine and memory limits for both arms")
    alarms = []
    solo, baseline = _arm(singles, 1, alarms)
    pair, candidate = _arm([packed], 2, alarms)
    if pair.keys() != solo.keys():
        raise ValueError("Both arms must measure the same seeds")
    slowdowns = {}
    for seed, a in solo.items():
        b = pair[seed]
        if a["recipe_sha256"] != b["recipe_sha256"]:
            raise ValueError(f"Seed {seed} has different recipes")
        if (a["steps"], a["science"], a.get("clean_resets")) != (b["steps"], b["science"], b.get("clean_resets")):
            alarms.append(f"Seed {seed} changed step count or outcome")
        slowdowns[seed] = b["elapsed_seconds"] / a["elapsed_seconds"]
    saving = None
    if candidate["verified_results"] == baseline["verified_results"] == 2:
        saving = 1 - candidate["vm_hours"] / baseline["vm_hours"]
        if saving <= 0:
            alarms.append("Packing did not reduce VM hours per result")
    return dict(
        species=packed["species"],
        machine=packed["machine"],
        singles=baseline,
        packed=candidate,
        elapsed_ratio_by_seed=slowdowns,
        vm_hours_saved_fraction=saving,
        alarms=alarms,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path, help="Local JSON job inventory for a two-slot preflight")
    mode.add_argument("--compare", type=Path, help="Local JSON timings and outcomes for both arms")
    mode.add_argument("--local", type=Path, help="Run four local Hold quick tests into a new directory (Linux only)")
    parser.add_argument("--species")
    parser.add_argument("--seeds", type=int, nargs=2)
    args = parser.parse_args()
    if args.local and not (args.species and args.seeds):
        parser.error("Local benchmarking requires --species and --seeds")
    if not args.local and (args.species or args.seeds):
        parser.error("Species and seeds apply only to --local")
    try:
        if args.local:
            from .benchmark_local import collect

            result = compare(collect(args.local, args.species, args.seeds))
        else:
            payload = json.loads((args.plan or args.compare).read_bytes())
            result = capacity(payload) if args.plan else compare(payload)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"Invalid benchmark input: {exc}")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    if result.get("alarms"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
