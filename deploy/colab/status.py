"""Read account capacity and owned run markers without executing code in a kernel."""

import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

from examples.shared import aerial_config

from . import cli
from .client import client_status
from .monitor import training_health
from .queue import Store, observe
from .transport import Colab


def _inspect(store, record, client, live, args):
    report = observe(store, record, client, live, args.drive_root)
    if not report["attempt"] or "hardware" not in report:
        return report
    log = store.log(report["run_id"], report["attempt"])
    report["client"] = client_status(log)
    if report["status"] != "active":
        return report
    issues = report["issues"] = []
    state = report["client"]["state"]
    if state in ("exited", "stale", "launch_failed"):
        issues.append(f"client_{state}")
    if "event" not in report:
        issues.append("missing_marker")
    form = record["job"]["settings"]
    # Aerial pilots report job phases and a final decision count without periodic checkpoints.
    if report.get("event") != "training" or form["SPECIES"] in aerial_config.SPECIES:
        return report
    # Cache each observation separately from the authoritative submission journal.
    # A stale counter, missing file or lost CLI never changes the admission decision.
    cache = log.with_suffix(".health")
    try:
        previous = json.loads(cache.read_text())
    except (OSError, ValueError):
        previous = None
    receipt = dict(
        report, species=form["SPECIES"], seed=form["SEED"], embodiment=form["EMBODIMENT"], behavior=form["BEHAVIOR"]
    )
    if "CHECKPOINT_EVERY" in form:
        receipt["checkpoint_every"] = int(form["CHECKPOINT_EVERY"])
    health = training_health(
        receipt,
        read_json=lambda path: client.read_json(report["session"], path),
        drive=args.drive_root,
        previous=previous if isinstance(previous, dict) else None,
        stale_after=args.stale_after,
    )
    if health:
        report["training"] = health
        issues.extend(health["issues"])
        if "steps" in health:
            with NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as out:
                temp = Path(out.name)
                try:
                    json.dump(health, out)
                    out.flush()
                    temp.replace(cache)
                finally:
                    temp.unlink(missing_ok=True)
    return report


def main(argv=None):
    parser = cli.parser(__doc__, write=False)
    parser.add_argument("--offline", action="store_true", help="Read saved evidence without contacting Colab")
    parser.add_argument("--drive-root", type=Path, help="Optional local My Drive directory containing mesozoic-labs")
    parser.add_argument("--run-id", help="Show one logical run")
    parser.add_argument("--watch", type=int, metavar="SECONDS", help="Repeat live checks until no owned run is active")
    parser.add_argument(
        "--stale-after",
        type=int,
        default=1800,
        metavar="SECONDS",
        help="Warn when training or checkpoint counters stop advancing (default 1800)",
    )
    args = parser.parse_args(argv)
    if args.stale_after < 1 or (args.watch is not None and (args.offline or args.watch < 30)):
        parser.error("Use a positive stale interval and a live watch interval of at least 30 seconds")
    store = Store(args.state_dir)
    names = [args.run_id] if args.run_id else sorted(p.stem for p in store.root.glob("*.json"))
    client = Colab(args.auth)
    while True:
        records = [store.load(name) for name in names]
        if not args.offline and any(row["auth"] != args.auth for row in records):
            parser.error("Use the original --auth method for this state directory")
        live = None if args.offline else client.inventory()
        report = {"runs": [_inspect(store, row, client, live, args) for row in records]}
        if live:
            report.update(assignments=len(live.slots), balance=live.balance, units_per_hour=live.rate)
        print(json.dumps(report, indent=None if args.watch else 2), flush=True)
        if not args.watch or not any(row.get("active") for row in report["runs"]):
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    cli.run(main)
