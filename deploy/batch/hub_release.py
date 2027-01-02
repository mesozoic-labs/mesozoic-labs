"""Review and publish a certified Batch seed group from a private GitHub Actions run."""

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from environments.shared import hub
from environments.shared.model_id import ModelId
from environments.shared.result_bundle import load_provenance
from environments.shared.species_names import curriculum_species_ids
from environments.shared.stage_manifest import load_stage_manifest

from .hub import stage_runs


def _summary(markdown: str) -> None:
    print(markdown)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
        print(markdown, file=stream)


def _approval(directory: Path, repo: str, visibility: str) -> str:
    # The seed JSON files already contain the digest of every ZIP, including parents.
    # Bind the preview to both repositories' code and the complete published selection.
    evidence = {str(p.relative_to(directory)): p.read_text(encoding="utf-8") for p in directory.rglob("*.json")}
    plan = [os.environ["GITHUB_SHA"], os.environ["PUBLISHER_SHA"], repo, visibility, evidence]
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:24]


def _archive_table(stage: Path) -> str:
    """Show every included parent so an operator can review its evidence before release."""
    archives = {}
    for path in sorted((stage / "seeds").glob("*.json")):
        for item in json.loads(path.read_text(encoding="utf-8"))["archives"]:
            archives[item["run_id"]] = item["sha256"]
    rows = "\n".join(f"| `{run}` | `{digest}` |" for run, digest in archives.items())
    return f"| Included run | Archive digest |\n| --- | --- |\n{rows}"


def main() -> None:
    species = os.environ["SPECIES"]
    behavior = os.environ["BEHAVIOR"]
    ids = [value.strip() for value in os.environ["RUN_IDS"].split(",")]
    default = os.environ.get("DEFAULT_SEED", "").strip()
    visibility = os.environ.get("VISIBILITY", "private")
    mode = os.environ.get("MODE", "preview")
    approval = os.environ.get("APPROVAL", "").strip()
    if any(not re.fullmatch(r"[0-9a-f]{40}", os.environ.get(k, "")) for k in ("GITHUB_SHA", "PUBLISHER_SHA")):
        raise ValueError("Expected full caller and publisher commit SHAs")
    if species not in curriculum_species_ids():
        raise ValueError("Expected an anatomical land species")
    model = ModelId(species, "anatomical")
    if behavior not in {entry.id for entry in load_stage_manifest(model).stages if entry.deliverable}:
        raise ValueError("Expected an exact deliverable behavior ID for this species")
    if default and not re.fullmatch(r"[0-9]+", default):
        raise ValueError("Expected a nonnegative integer default seed")
    if visibility not in ("private", "public") or mode not in ("preview", "publish"):
        raise ValueError("Invalid visibility or mode")
    if mode == "preview" and approval:
        raise ValueError("Leave approval blank for preview")
    if mode == "publish":
        if not re.fullmatch(r"[0-9a-f]{24}", approval):
            raise ValueError("Supply the approval code from a matching preview")
        if not os.environ.get("HF_TOKEN", "").strip():
            raise ValueError("Configure the HF_TOKEN Actions secret before publishing")

    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "release"
        with TemporaryDirectory() as staging:
            runs = stage_runs(species, ids, Path(staging))
            if default:
                matches = [run for run in runs if load_provenance(run)["training_seed"] == int(default)]
                if len(matches) != 1:
                    raise ValueError("The default seed must identify exactly one selected run")
                runs.remove(matches[0])
                runs.insert(0, matches[0])
            record = hub._pack(runs[0], directory, runs[1:])

        if record["behavior"] != behavior or ModelId.from_record(record) != model or record["algorithm"] != "PPO":
            raise ValueError("Selected runs do not match the requested species, behavior and anatomical PPO tree")
        repo = hub._repository(model, record["algorithm"])
        seeds = record["seeds"]
        required = record["required_seeds"]
        rows = "\n".join(f"| {seed} | `{run}` |" for seed, run in seeds.items())
        archives = sorted((directory / "runs").glob("*.zip"))
        size = sum(path.stat().st_size for path in archives)
        _summary(
            f"## {behavior} · {record['status']}\n\n"
            f"Destination **{visibility}** `{repo}`  \n"
            f"Default seed **{record['default_seed']}** · {len(seeds)} passing · {required} required  \n"
            f"{len(archives)} sealed archives including parents ({size:,} bytes)  \n"
            f"Publisher `{os.environ['PUBLISHER_SHA']}`\n\n"
            f"| Training seed | Run ID |\n| --- | --- |\n{rows}\n\n"
            f"{_archive_table(directory / behavior)}\n"
        )
        if len(seeds) < required:
            if mode == "publish":
                raise ValueError("Cannot publish a provisional seed group")
            _summary("Provisional group. Include more independent passing seeds to publish.")
            return
        code = _approval(directory, repo, visibility)
        if mode == "preview":
            _summary(f"Preview only. Review the complete sealed evidence before publishing.\n\nApproval code `{code}`")
            return
        if code != approval:
            raise ValueError("Approval does not match the release. Run a new preview.")
        revision = hub._upload(directory, record, repo_id=repo, public=visibility == "public")
        _summary(f"Published [`{revision}`](https://huggingface.co/{repo}/tree/{revision}/{behavior}). Pin this SHA.")


if __name__ == "__main__":
    main()
