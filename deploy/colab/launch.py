"""Preview or fill slots for one SB3 notebook campaign."""

import argparse
import json
import time
import tomllib
from dataclasses import asdict

from . import cli
from .notebook import aerial_pilot
from .plan import Campaign, source
from .queue import submit


def dispatch(store, client, limits, scripts):
    """One pass, serialized even across independent invocations. Never wait for training."""
    with store.lock():
        store.register([job for job, _ in scripts], client.auth)
        for job, script in scripts:
            record = store.load(job.run_id)
            if record.get("reservation"):
                raise RuntimeError(f"Review unresolved allocation for {job.run_id}")
            if record["attempts"]:
                continue
            inventory = client.inventory()
            if inventory.balance <= limits.min_units:
                raise RuntimeError("Insufficient credit above reserve. Pending runs stay queued.")
            if not limits.available(inventory):
                return False
            print(f"Requesting a runtime for {job.run_id}", flush=True)
            if not submit(store, record, script, client, limits, after=0):
                return False
            print(f"Notebook accepted for {job.run_id}", flush=True)
    return True


def main(argv=None):
    parser = cli.parser(__doc__)
    default_hardware = parser.get_default("hardware")
    parser.set_defaults(hardware=None)
    parser.add_argument("--manifest", help="TOML campaign, instead of notebook options")
    parser.add_argument("--watch", action="store_true", help="Recheck pending slots hourly in this terminal")
    group = parser.add_argument_group("notebook options")
    group.add_argument("--campaign", help="Unique name for these independent seeds (default sb3)")
    group.add_argument(
        "--species", nargs="+", help="Binomial IDs or all for models supporting the requested behavior (default hold)"
    )
    group.add_argument("--seeds", nargs="+", type=int)
    group.add_argument("--behavior", help="Quetzalcoatlus defaults to glide. Name a pilot behavior to train it.")
    group.add_argument("--embodiment")
    group.add_argument("--algorithm")
    group.add_argument("--run-kind", choices=("quick_test", "certify", "screen"))
    group.add_argument("--trunk-from", help="Parent run ID. Aerial pilots start from scratch if omitted.")
    group.add_argument("--n-envs", type=int)
    group.add_argument("--total-timesteps", type=int)
    group.add_argument("--checkpoint-every", type=int)
    group.add_argument("--eval-freq", type=int)
    group.add_argument("--replay-dashboard", action=argparse.BooleanOptionalAction, help="Add annotated land videos")
    args = parser.parse_args(argv)
    options = {k: v for k, v in vars(args).items() if k in Campaign.__dataclass_fields__ and v is not None}
    if args.manifest:
        if options:
            parser.error("Choose --manifest or notebook options")
        with open(args.manifest, "rb") as handle:
            options = tomllib.load(handle)
    if not {"species", "seeds"} <= options.keys() <= Campaign.__dataclass_fields__.keys():
        parser.error("Supply species, seeds and supported campaign options only")
    if args.watch and not args.submit:
        parser.error("--watch requires --submit")
    revision, notebook = source()
    jobs = Campaign(**options).jobs(revision)
    if not args.hardware:
        pilots = all(aerial_pilot(job.settings["SPECIES"], job.settings["BEHAVIOR"]) for job in jobs)
        args.hardware = ("CPU",) if pilots else default_hardware
    store, client, limits = cli.context(args)
    # Validate the whole campaign before spending any credits.
    scripts = [(job, job.script(notebook)) for job in jobs]
    if not args.submit:
        print(json.dumps({"limits": asdict(limits), "jobs": [asdict(job) for job in jobs]}, indent=2))
        return
    while not dispatch(store, client, limits, scripts):
        if not args.watch:
            print("No eligible runtime available. Rerun the same command to continue the queue.")
            return
        print("Waiting one hour for capacity. Ctrl-C stops polling and leaves submitted notebooks alone.", flush=True)
        time.sleep(3600)
    print("All jobs submitted previously or in this pass. Check results with python -m deploy.colab.status.")


if __name__ == "__main__":
    cli.run(main)
