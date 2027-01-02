"""Preview or publish anatomical PPO runs and their parents from Cloud Storage."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared.hub import add_publish_options, publish_command
from environments.shared.hub_bundle import validate_run_id
from environments.shared.species_names import curriculum_species_ids

from .bucket import Bucket
from .parents import stage_parents
from .recipe import destination, validate_bucket


def stage_runs(species: str, run_ids: list[str], directory: Path) -> list[Path]:
    """Validate the whole selection before opening the read-only GCS connection."""
    name = os.environ.get("GCS_BUCKET", "")
    validate_bucket(name)
    selected = [validate_run_id(value) for value in run_ids]
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Provide each published run ID only once")
    tree = destination(species, "certify")
    root = directory / tree
    stage_parents(Bucket.connect(name), tree, root, selected[0], replicates=selected[1:])
    return [root / value for value in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("species", choices=curriculum_species_ids())
    parser.add_argument("run_id", help="Published run ID, without the Batch attempt suffix")
    parser.add_argument("replicates", nargs="*", help="Additional published runs of the same behavior on other seeds")
    add_publish_options(parser)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        runs = stage_runs(args.species, [args.run_id, *args.replicates], Path(tmp))
        publish_command(runs[0], args, replicates=runs[1:])


if __name__ == "__main__":
    main()
