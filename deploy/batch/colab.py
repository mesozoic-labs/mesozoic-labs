"""Export selected training runs for Batch using Cloud Storage or Drive."""

import argparse
from pathlib import Path

from environments.shared.result_bundle import (
    refuse_output_inside_run,
    verify_artifact_manifest,
)
from environments.shared.run_archive import write_run_archive

from .archives import check_identity
from .recipe import MAX_ARCHIVE_BYTES, valid_run_name


def export_run(run: Path, output_dir: Path) -> Path:
    """Package only sealed evidence. Leave the source and any previous export untouched."""
    run = run.resolve()
    refuse_output_inside_run(output_dir, protected_dirs=(run.parent,))
    manifest = verify_artifact_manifest(run)
    if not valid_run_name(run.name) or manifest["run_id"] != run.name:
        raise ValueError("Expected the original Colab run ID as the folder name")
    check_identity(run, run, colab=True)
    return write_run_archive(run, output_dir, manifest, max_bytes=MAX_ARCHIVE_BYTES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Original anatomical/ppo/<run_id> directories")
    parser.add_argument("--output-dir", type=Path, required=True, help="Private directory outside logs")
    args = parser.parse_args()
    for run in args.runs:
        run = run.resolve()
        path = export_run(run, args.output_dir)
        print(f"Created {path}. For Drive, use --colab-run {run.parents[2].name}/{run.name}")


if __name__ == "__main__":
    main()
