"""Clear a reviewed, absent pre-submission allocation. Never release or retry a session."""

from . import cli
from .queue import Store
from .transport import Colab


def main(argv=None):
    parser = cli.parser(__doc__, write=False)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--absent-session", required=True, help="Reviewed session name from check_allocation")
    args = parser.parse_args(argv)
    store = Store(args.state_dir)
    with store.lock():
        record = store.load(args.run_id)
        if record["auth"] != args.auth or record.get("reservation", {}).get("name") != args.absent_session:
            parser.error("No matching pending reservation. Submitted attempts cannot be cleared.")
        client = Colab(args.auth)
        if any(s.name is None or s.name == args.absent_session for s in client.inventory().slots):
            parser.error("Live or unrecognized session. Check the account and leave the journal intact.")
        del record["reservation"]
        store.save(record)
    print("Cleared the unsubmitted reservation. No runtime or submitted attempt changed.")


if __name__ == "__main__":
    cli.run(main)
