"""Validate archived Batch and Colab run identities and read their ZIPs."""

from environments.shared.result_bundle import load_provenance
from environments.shared.result_bundle.naming import sb3_output_identity
from environments.shared.run_archive import relative_path as relative_path
from environments.shared.run_archive import unpack_run as _unpack_run
from environments.shared.run_tree import CERTIFY, run_placement_error, tree_kind

from .recipe import MAX_ARCHIVE_BYTES, destination


def check_identity(run, target, *, colab=False):
    """Compare the sealed identity with the original or intended notebook path."""
    record = load_provenance(run)
    if not target.parent.match(destination(record.get("species"), CERTIFY if colab else tree_kind(target))):
        raise ValueError("Unexpected species or anatomical PPO run tree")
    if problem := run_placement_error(target, provenance=record):
        raise ValueError(problem)
    algorithm, _ = sb3_output_identity(record.get("algorithm"), record.get("backend"))
    if algorithm != "PPO" or record.get("run_id") != target.name:
        raise ValueError("Archive provenance does not match the selected run")


def unpack_run(path, run, *, colab=False, include=None):
    return _unpack_run(path, run, max_bytes=MAX_ARCHIVE_BYTES, stored_only=colab, include=include)
