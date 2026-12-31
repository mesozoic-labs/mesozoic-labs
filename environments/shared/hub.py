"""Publish certified SB3 runs to Hugging Face and restore a pinned release."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .ancestors import CertifiedAncestor
from .hub_bundle import validate_replicates, validate_run_id, verify_release
from .model_id import ModelId
from .record_fields import is_sha256_digest
from .result_bundle import load_provenance, refuse_output_inside_run, sha256_file, verify_artifact_manifest
from .result_bundle.naming import sb3_output_identity
from .run_archive import unpack_run, write_run_archive
from .run_layout import RunLayout
from .stage_manifest import load_stage_manifest

_SCHEMA = "mesozoic.hub-release/v1"
_GROUP_SCHEMA = "mesozoic.hub-seeds/v1"
_MAX_BYTES = 8 * 1024**3  # Per sealed run, as in the Batch Colab importer.


def _client():
    try:
        import huggingface_hub
    except ImportError as exc:
        raise RuntimeError('Install the Hub client with pip install -e ".[train,hub]" -c constraints.txt') from exc
    return huggingface_hub


def _repository(model: ModelId, algorithm: str) -> str:
    return f"mesozoic-labs/{model.species.replace('_', '-')}-{model.embodiment}-{algorithm.lower()}"


@dataclass(frozen=True)
class CertifiedModel:
    """A verified training parent and the particular pair selected by its gate."""

    run_dir: Path
    behavior: str
    training_seed: int
    policy: Path
    vecnormalize: Path
    model_hash: str
    normalization_hash: str

    def load(self) -> tuple[Any, Any]:
        """Load the trusted policy and frozen vector environment. Close the environment after use."""
        from .hub_inference import load_policy

        if sha256_file(self.policy) != self.model_hash or sha256_file(self.vecnormalize) != self.normalization_hash:
            raise ValueError("The certified checkpoint pair changed after download")
        return load_policy(self.run_dir, self.behavior, self.policy, self.vecnormalize)


def _metadata(run: Path, node: CertifiedAncestor) -> dict[str, Any]:
    provenance = load_provenance(run)
    model = ModelId.from_record(provenance)
    algorithm, _ = sb3_output_identity(provenance["algorithm"], provenance["backend"])
    target = provenance["deliverables"][provenance["target_deliverable"]]
    return {
        "schema": _SCHEMA,
        **model.record(),
        "algorithm": algorithm,
        "behavior": node.stage_id,
        "run_id": validate_run_id(run.name),
        "training_seed": provenance["training_seed"],
        "repository_commit": provenance["repository_commit"],
        "policy": node.model_zip.relative_to(run).as_posix(),
        "vecnormalize": node.normalization_path.relative_to(run).as_posix(),
        "model_hash": target["model_hash"],
        "normalization_hash": target["normalization_hash"],
        "gate_kind": target["gate_kind"],
        "task_sha256": node.task_sha256,
        "gate_sha256": node.gate_sha256,
        "sealed_provisional": target["provisional"],
        "sealed_replication_count": target["replication"]["count"],
    }


def _card(release: dict[str, Any]) -> str:
    rows = []
    for seed, run in release["seeds"].items():
        rows.append(f"| [{seed}](seeds/{seed}.json) | `{run}` |")
    table = "\n".join(rows)
    return f"""# {release["species"]} ({release["embodiment"]}) · {release["behavior"]}

**{release["algorithm"]} · {release["status"]}**

The default checkpoint comes from training seed **{release["default_seed"]}**.
The table lists each seed that passed the `{release["gate_kind"]}` gate for this recipe.
The stage requires {release["required_seeds"]} passing training seed(s).

| Training seed | Certified run |
| --- | --- |
{table}

Each seed links to its training revision, selected checkpoint pair, archive hashes and parent order.
Each archive includes the original configuration, evaluation evidence and provenance.
Only load policies from authors and revisions you trust. SB3 and VecNormalize use pickle.
"""


def _archive(source: Path, directory: Path) -> dict[str, str]:
    manifest = verify_artifact_manifest(source)
    archive = write_run_archive(source, directory, manifest, max_bytes=_MAX_BYTES)
    digest = sha256_file(archive)
    archive.rename(directory / (digest.removeprefix("sha256:") + ".zip"))
    return {"run_id": source.name, "sha256": digest}


def _pack(run: Path, destination: Path, replicates: Sequence[Path]) -> dict[str, Any]:
    """Publish exactly the specified compatible seeds. Keep shared ancestors only once."""
    verified = [verify_release(path.resolve()) for path in (run, *replicates)]
    required = validate_replicates([node for _, node in verified])
    primary = verified[0][1]
    stage = destination / primary.stage_id
    (stage / "seeds").mkdir(parents=True)
    packed: dict[Path, dict[str, str]] = {}
    seeds: dict[int, str] = {}
    for runs, node in verified:
        record = _metadata(runs[-1], node)
        for source in runs:
            if source not in packed:
                packed[source] = _archive(source, destination / "runs")
        record["archives"] = [packed[source] for source in runs]
        seed = record["training_seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError(f"Invalid training seed in {node.run_id}")
        seeds[seed] = record["run_id"]
        (stage / "seeds" / f"{seed}.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    count = len(seeds)
    status = "provisional" if count < required else "replicated" if count > 1 else "certified"
    release = {
        "schema": _GROUP_SCHEMA,
        **ModelId.from_record(primary.verdict).record(),
        "algorithm": load_provenance(primary.source_run_dir)["algorithm"],
        "behavior": stage.name,
        "gate_kind": primary.verdict["gate_kind"],
        "default_seed": next(iter(seeds)),
        "seeds": seeds,
        "required_seeds": required,
        "status": status,
    }
    (stage / "release.json").write_text(json.dumps(release, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (stage / "README.md").write_text(_card(release), encoding="utf-8")
    return release


def publish_model(
    run_dir: Path, *, replicates: Sequence[Path] = (), repo_id: str | None = None, public: bool = False
) -> str:
    """Upload one certified behavior in a single commit and return its immutable Hub SHA.

    Uses the Hub's configured token. Refuse an existing repo with different visibility.
    """
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        record = _pack(run_dir, directory, replicates)
        return _upload(directory, record, repo_id=repo_id, public=public)


def _upload(directory: Path, record: dict[str, Any], *, repo_id: str | None, public: bool) -> str:
    """Commit the exact package built by _pack, including after a reviewed Batch preview."""
    model = ModelId.from_record(record)
    repo = repo_id or _repository(model, record["algorithm"])
    api = _client().HfApi()
    api.create_repo(repo_id=repo, repo_type="model", private=not public, exist_ok=True)
    info = api.model_info(repo)
    if info.private != (not public):
        raise ValueError("Repository visibility mismatch. Review the destination and --public flag.")
    if not any(file.rfilename == "README.md" for file in info.siblings or []):
        (directory / "README.md").write_text(
            "---\nlibrary_name: stable-baselines3\npipeline_tag: reinforcement-learning\n---\n\n"
            f"# {model} · {record['algorithm']}\n\n"
            "Each published behavior has a model card and a release.json in its folder. "
            "Pin this repository's full commit SHA to reproduce a release.\n\n"
            "[Loading instructions](https://github.com/mesozoic-labs/mesozoic-labs/blob/main/docs/MODEL_HUB.md)\n",
            encoding="utf-8",
        )
    commit = api.upload_folder(
        repo_id=repo,
        folder_path=directory,
        commit_message=f"Publish certified {record['behavior']} for {len(record['seeds'])} training seed(s)",
        parent_commit=info.sha,
    )
    return str(commit.oid)


def _unpack(archive: Path, run: Path) -> None:
    names, _ = unpack_run(archive, run, max_bytes=_MAX_BYTES, stored_only=True)
    manifest = verify_artifact_manifest(run)
    seal = RunLayout(run).manifest_path.relative_to(run).as_posix()
    if names != {entry["path"] for entry in manifest["files"]} | {seal}:
        raise ValueError("Hub archive contains files outside the artifact manifest")


def download_model(
    model: ModelId,
    *,
    behavior: str,
    revision: str,
    seed: int | None = None,
    output_dir: Path,
    algorithm: str = "ppo",
    repo_id: str | None = None,
    trust_repo: bool = False,
) -> CertifiedModel:
    """Restore verified sibling runs to a new log base. Trust is required even for training reuse."""
    if not trust_repo:
        raise ValueError(
            "SB3 files can execute code. Review the publisher and revision before setting trust_repo=True."
        )
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Pin a full 40-character lowercase Hub commit SHA")
    algorithm, _ = sb3_output_identity(algorithm)
    manifest = load_stage_manifest(model)
    stage = manifest.resolve_behavior(behavior).id
    repo = repo_id or _repository(model, algorithm)
    output_dir = output_dir.parent.resolve() / output_dir.name
    refuse_output_inside_run(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")

    def fetch(filename: str) -> Path:
        return Path(_client().hf_hub_download(repo_id=repo, filename=filename, revision=revision))

    # A new publication changes the default group. Earlier seed files are
    # still directly accessible at the pinned revision.
    identity = {**model.record(), "algorithm": algorithm, "behavior": stage}
    default_run = None
    if seed is None:
        group = json.loads(fetch(f"{stage}/release.json").read_text(encoding="utf-8"))
        fields = {**identity, "schema": _GROUP_SCHEMA}
        if not isinstance(group, dict) or any(group.get(k) != v for k, v in fields.items()):
            raise ValueError("Invalid Hub seed group")
        seeds = group.get("seeds")
        if not isinstance(seeds, dict):
            raise ValueError("Invalid Hub seed inventory")
        seed = group.get("default_seed")
        default_run = validate_run_id(seeds.get(str(seed)))
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative training seed")
    record = json.loads(fetch(f"{stage}/seeds/{seed}.json").read_text(encoding="utf-8"))
    expected = {"schema": _SCHEMA, **identity, "training_seed": seed}
    if not isinstance(record, dict) or any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Release identity does not match the requested model and behavior")
    archives = record.get("archives")
    if not isinstance(archives, list) or not 1 <= len(archives) <= len(manifest.chain_for(stage)):
        raise ValueError("Invalid release chain length")
    target = validate_run_id(record.get("run_id"))
    if default_run is not None and default_run != target:
        raise ValueError("The default training seed names a different run")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        base = Path(tmp) / "logs"
        tree = model.path(base) / algorithm.lower()
        runs = []
        for entry in archives:
            if not isinstance(entry, dict) or not is_sha256_digest(entry.get("sha256")):
                raise ValueError("Invalid Hub archive digest")
            run = tree / validate_run_id(entry.get("run_id"))
            run.mkdir(parents=True)
            digest = entry["sha256"]
            archive = fetch(f"runs/{digest[7:]}.zip")
            if archive.stat().st_size > _MAX_BYTES or sha256_file(archive) != digest:
                raise ValueError("Hub archive size or hash mismatch")
            _unpack(archive, run)
            runs.append(run)
        chain, node = verify_release(runs[-1])
        if runs[-1].name != target or chain != runs:
            raise ValueError("Release does not contain the certified parent chain in order")
        if record != {**_metadata(runs[-1], node), "archives": archives}:
            raise ValueError("Release metadata disagrees with the certified target")
        base.rename(output_dir)
    restored = model.path(output_dir) / algorithm.lower() / target
    return CertifiedModel(
        restored,
        stage,
        seed,
        restored / record["policy"],
        restored / record["vecnormalize"],
        node.model_sha256,
        node.normalization_sha256,
    )


def load_pretrained(
    model: ModelId,
    *,
    behavior: str,
    revision: str,
    seed: int | None = None,
    algorithm: str = "ppo",
    repo_id: str | None = None,
    trust_repo: bool = False,
) -> tuple[Any, Any]:
    """Download and load a pinned policy with its frozen environment, using the Hub file cache."""
    with TemporaryDirectory() as tmp:
        return download_model(
            model,
            output_dir=Path(tmp) / "logs",
            behavior=behavior,
            revision=revision,
            seed=seed,
            algorithm=algorithm,
            repo_id=repo_id,
            trust_repo=trust_repo,
        ).load()


def add_publish_options(publish: argparse.ArgumentParser) -> None:
    publish.add_argument("--repo-id", help="Override the default mesozoic-labs model repository")
    publish.add_argument("--upload", action="store_true", help="Commit the full sealed chain to the Hub")
    publish.add_argument("--public", action="store_true", help="Use a public destination (default private)")


def publish_command(run_dir: Path, args: argparse.Namespace, *, replicates: Sequence[Path] = ()) -> None:
    if args.upload:
        print("Hub commit:", publish_model(run_dir, replicates=replicates, repo_id=args.repo_id, public=args.public))
    else:
        with TemporaryDirectory() as tmp:
            record = _pack(run_dir, Path(tmp), replicates)
            print(json.dumps(record, indent=2))
            print("Visibility:", "public" if args.public else "private")
            print("Destination:", args.repo_id or _repository(ModelId.from_record(record), record["algorithm"]))
            for archive in sorted((Path(tmp) / "runs").glob("*.zip")):
                print(f"{archive.stem}  {archive.stat().st_size:,} bytes")
            print("Preview only. Review all sealed files for private data before adding --upload.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish = commands.add_parser(
        "publish", allow_abbrev=False, help="Validate and preview a certified release, optionally upload it"
    )
    publish.add_argument("run_dir", type=Path, help="Default certified run")
    publish.add_argument("replicates", nargs="*", type=Path, help="Other certified runs of the same recipe")
    add_publish_options(publish)
    load = commands.add_parser(
        "load", allow_abbrev=False, help="Verify and restore a pinned model as a training parent"
    )
    load.add_argument("--species", required=True)
    load.add_argument("--embodiment", required=True)
    load.add_argument("--algorithm", default="ppo", choices=("ppo", "sac"))
    load.add_argument("--behavior", required=True)
    load.add_argument("--seed", type=int, help="Select a specific training seed instead of the publisher's default")
    load.add_argument("--repo-id")
    load.add_argument("--revision", required=True, help="Full Hub commit SHA")
    load.add_argument("--output-dir", type=Path, required=True, help="New directory outside existing runs")
    load.add_argument("--trust-repo", action="store_true", help="Trust this publisher and revision to run pickle code")
    args = parser.parse_args()
    if args.command == "publish":
        publish_command(args.run_dir, args, replicates=args.replicates)
    else:
        result = download_model(
            ModelId(args.species, args.embodiment),
            behavior=args.behavior,
            revision=args.revision,
            seed=args.seed,
            algorithm=args.algorithm,
            output_dir=args.output_dir,
            repo_id=args.repo_id,
            trust_repo=args.trust_repo,
        )
        print(f"Certified {result.behavior} policy (seed {result.training_seed}): {result.policy}")
        print(f"VecNormalize: {result.vecnormalize}")
        print(f"Training parent: {result.run_dir}")


if __name__ == "__main__":
    main()
