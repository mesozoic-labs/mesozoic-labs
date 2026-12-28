"""Request one explicit PPO continuation for a released run, using its original settings."""

import json
from dataclasses import asdict
from pathlib import Path

from . import cli
from .plan import Job, source
from .queue import submit


def main(argv=None):
    parser = cli.parser(__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--drive-root", type=Path, help="Also check saved attempt evidence under this My Drive directory"
    )
    parser.add_argument("--after-attempt", type=int, help="Reviewed attempt number, required for --submit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stage", default="", help="Interrupted land stage (defaults to target)")
    group.add_argument("--checkpoint", default="", help="Relative path of the latest swimmer checkpoint")
    args = parser.parse_args(argv)
    store, client, limits = cli.context(args)
    record = store.load(args.run_id)
    job = Job(**record["job"])
    number = len(record["attempts"])
    if not number or record.get("reservation"):
        parser.error("Review the existing allocation. Only a previous submission can be resumed.")
    if args.submit and args.after_attempt != number:
        parser.error("Pass --after-attempt matching the latest reviewed attempt")
    revision, notebook = source()
    if job.revision != revision:
        parser.error(f"Use the original checkout at {job.revision}")
    script = job.script(notebook, number + 1, stage=args.stage, checkpoint=args.checkpoint)
    if not args.submit:
        print(
            json.dumps(
                dict(
                    job=asdict(job),
                    after_attempt=number,
                    stage=args.stage or None,
                    checkpoint=args.checkpoint or None,
                    limits=asdict(limits),
                ),
                indent=2,
            )
        )
        return
    with store.lock():
        current = store.load(job.run_id)
        if current != record:
            raise RuntimeError("The attempt changed during review")
        if submit(store, current, script, client, limits, after=number, drive=args.drive_root):
            print(f"Continuation submitted for {job.run_id}. Check progress to confirm checkpoint recovery.")
        else:
            print("No eligible slot or credit above reserve. No continuation submitted.")


if __name__ == "__main__":
    cli.run(main)
