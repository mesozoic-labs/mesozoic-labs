"""Read account capacity and owned run markers without executing code in a kernel."""

import json
from pathlib import Path

from . import cli
from .queue import Store, observe
from .transport import Colab


def main(argv=None):
    parser = cli.parser(__doc__, write=False)
    parser.add_argument("--offline", action="store_true", help="Read saved evidence without contacting Colab")
    parser.add_argument("--drive-root", type=Path, help="Optional local My Drive directory containing mesozoic-labs")
    parser.add_argument("--run-id", help="Show one logical run")
    args = parser.parse_args(argv)
    store = Store(args.state_dir)
    names = [args.run_id] if args.run_id else sorted(p.stem for p in store.root.glob("*.json"))
    records = [store.load(name) for name in names]
    if not args.offline and any(row["auth"] != args.auth for row in records):
        parser.error("Use the original --auth method for this state directory")
    client = Colab(args.auth)
    live = None if args.offline else client.inventory()
    report = {"runs": [observe(store, row, client, live, args.drive_root) for row in records]}
    if live:
        report.update(assignments=len(live.slots), balance=live.balance, units_per_hour=live.rate)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli.run(main)
