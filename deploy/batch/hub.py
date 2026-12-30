"""Preview or publish anatomical PPO runs and their parents from Cloud Storage."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.hub import add_publish_options, publish_command
from environments.shared.hub_bundle import validate_run_id
from environments.shared.species_names import species_ids

from .bucket import Bucket
from .parents import stage_parents
from .recipe import destination, validate_bucket


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("species", choices=species_ids())
    parser.add_argument("run_id", help="Published run ID, without the Batch attempt suffix")
    parser.add_argument("replicates", nargs="*", help="Additional published runs of the same behavior on other seeds")
    add_publish_options(parser)
    args = parser.parse_args()
    name = os.environ.get("GCS_BUCKET", "")
    validate_bucket(name)
    run_id = validate_run_id(args.run_id)
    replicates = [validate_run_id(value) for value in args.replicates]
    if len({run_id, *replicates}) != 1 + len(replicates):
        raise ValueError("Provide each published run ID only once")
    tree = destination(args.species, "certify")
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / tree
        stage_parents(Bucket.connect(name), tree, root, run_id, replicates=replicates)
        publish_command(root / run_id, args, replicates=[root / value for value in replicates])


if __name__ == "__main__":
    main()
