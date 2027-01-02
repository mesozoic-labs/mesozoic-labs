"""Freeze and verify an anatomical PPO Hold comparison without launching work."""

import argparse
import io
import json
import os
import re
import subprocess
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from environments.shared.constants import PUBLICATION_PANEL_EPISODES
from environments.shared.hold_timing import HOLD_CONTROL_HZ, HOLD_SECONDS, SWIM_TIMESTEPS_MS
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.result_bundle.hashing import canonical_json_sha256
from environments.shared.run_tree import SCREEN
from environments.shared.seed_plan import paired_panel_seeds
from notebook_support.sb3 import cli, marine_training
from notebook_support.sb3.session import TrainingSession

from .recipe import batch_species, screen_config, staged_config

CADENCE = 50_000
KEY = "MESO_HOLD_RECIPES"
RECORD = "hold_campaign.json"


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPOSITORY_ROOT, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("Campaign requires a clean revision")
    return git("rev-parse", "HEAD")


def _settings(species, seed):
    # Use each entry point's real form parser without opening a run or allocating storage.
    base = dict(species=species, embodiment="anatomical", use_google_drive=False, auto_disconnect=False)
    settings = dict(seed=seed, checkpoint_every=CADENCE, eval_freq=CADENCE)
    args = ["--seed", str(seed), "--checkpoint-every", str(CADENCE), "--eval-freq", str(CADENCE)]
    swimmer = species in marine_training.SPECIES
    if swimmer:
        # Batch runs independent screens. The CLI and notebook default to certification.
        args.extend(["--run-kind", SCREEN])
        settings["run_kind"] = SCREEN
        config = screen_config(species, seed, "hold", dict(checkpoint_every=CADENCE, eval_freq=CADENCE))
    else:
        config = staged_config(species, "certify", CADENCE, CADENCE, seed=seed, trunk_from="")
    parsed = vars(cli._parser(species, "anatomical").parse_args(args))
    for values in (parsed, settings):
        session = TrainingSession(REPOSITORY_ROOT, display_inline=False)
        with redirect_stdout(io.StringIO()):
            session.configure_form({}, **base, **values)
        # Hold has no prerequisite. Batch resolves the notebook's "auto" to empty.
        expected = session.config
        if not swimmer and expected.trunk_from == "auto":
            expected = replace(expected, trunk_from="")
        if config != expected:
            raise ValueError(f"CLI, notebook and Batch differ for {species}")
    return config


def _model(species, config):
    if species in marine_training.SPECIES:
        from environments.shared.motion.marine_plant import current_plant

        return dict(
            plant_sha256=current_plant(species)["sha256"],
            integration_ms=list(SWIM_TIMESTEPS_MS),
            budget=marine_training.timestep_budget(config),
            evaluation=list(map(int, config.eval_seeds.split())),
            record_forces=config.record_forces,
            eval_workers=config.eval_workers,
        )
    from environments.shared.config import load_all_stages
    from environments.shared.species_names import require_model_id
    from environments.shared.stage_manifest import load_stage_manifest

    model = require_model_id(species, "anatomical")
    ref = load_stage_manifest(model).resolve_behavior("hold").reference
    curriculum = load_all_stages(model)[ref]["curriculum_kwargs"]
    resets, ranking = paired_panel_seeds(curriculum.get("min_eval_episodes", PUBLICATION_PANEL_EPISODES))
    # The checked-in snapshot is generated and checked by CI for this exact revision.
    identities = {}
    for line in (REPOSITORY_ROOT / "configs/digest_snapshot.generated.txt").read_text().splitlines():
        fields = line.split("\t")
        if fields[1:3] != [species, "anatomical"]:
            continue
        if (fields[0] == "plant" and fields[3] in {"physics_sha256", "policy_interface_sha256"}) or (
            fields[0] == "stage"
            and fields[3] == "hold"
            and fields[4] in {"task_sha256", "gate_sha256", "hyperparameters_sha256.PPO"}
        ):
            identities[fields[-2]] = fields[-1]
    if len(identities) != 5:
        raise ValueError(f"Incomplete Hold identity for {species}")
    return dict(
        **identities,
        budget=curriculum["timesteps"],
        evaluation=list(resets),
        selection=list(ranking),
        n_envs=config.n_envs,
    )


def recipe(species, seed, commit, image, *, config=None):
    expected = _settings(species, seed)
    if config is not None and replace(config, run_id="", mode="train") != expected:
        raise ValueError("Worker settings differ from the campaign recipe")
    record = dict(
        revision=commit,
        image_digest=image,
        species=species,
        training_seed=seed,
        behavior="hold",
        algorithm="ppo",
        embodiment="anatomical",
        control_hz=HOLD_CONTROL_HZ,
        horizon_s=HOLD_SECONDS,
        checkpoint_every=expected.checkpoint_interval,
        eval_freq=expected.eval_freq,
        **_model(species, expected),
    )
    return {**record, "recipe_sha256": canonical_json_sha256(record)}


def manifest(image, seeds):
    if not re.fullmatch("sha256:[0-9a-f]{64}", image):
        raise ValueError("Pin the image digest")
    if (
        not seeds
        or any(type(s) is not int or not 0 <= s < 2**32 - 1000 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use distinct valid seeds")
    commit = revision()
    rows = [recipe(species, seed, commit, image) for species in batch_species() for seed in seeds]
    return dict(schema="hold_campaign/v1", seeds=seeds, recipes=rows)


def bind(path, spec, image, seeds):
    """Check the entire cohort and bind only the requested seeds to the worker."""
    record = json.loads(Path(path).read_text())
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("seeds"), list)
        or record != manifest(image, record["seeds"])
    ):
        raise ValueError("Stale or mixed campaign manifest")
    species = spec["labels"]["species"]
    selected = {
        r["training_seed"]: r["recipe_sha256"]
        for r in record["recipes"]
        if r["species"] == species and r["training_seed"] in seeds
    }
    if set(selected) != set(seeds):
        raise ValueError("Seed missing from campaign")
    matrix = {}
    for row in record["recipes"]:
        matrix.setdefault(row["species"], {})[str(row["training_seed"])] = row["recipe_sha256"]
    binding = dict(cohort=canonical_json_sha256(matrix), matrix=matrix, recipes=selected)
    install(spec, json.dumps(binding, sort_keys=True))


def matches(receipt, cohort, species, seed):
    """Each recipe digest commits to the release, species, seed and resolved settings."""
    matrix = receipt.get("matrix")
    digest = receipt.get("recipe_sha256")
    return (
        isinstance(matrix, dict)
        and isinstance(matrix.get(species), dict)
        and type(seed) is int
        and type(receipt.get("seed")) is int
        and receipt["seed"] == seed
        and isinstance(digest, str)
        and re.fullmatch("sha256:[0-9a-f]{64}", digest) is not None
        and matrix[species].get(str(seed)) == digest
        and receipt.get("cohort") == cohort == canonical_json_sha256(matrix)
    )


def install(spec, hashes):
    runnable = spec["taskGroups"][0]["taskSpec"]["runnables"][0]
    runnable.setdefault("environment", {}).setdefault("variables", {})[KEY] = hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt", type=Path, required=True, help="Release receipt from publish.sh")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 60, 80])
    args = parser.parse_args()
    image = os.environ["IMAGE_DIGEST"]
    receipt = json.loads(args.receipt.read_text())
    if receipt != {"revision": revision(), "image_digest": image}:
        parser.error("Release receipt differs from this checkout or selected image")
    record = manifest(image, args.seeds)
    if record["recipes"][0]["revision"] != receipt["revision"]:
        parser.error("Checkout changed during preflight")
    with args.output.open("x") as file:
        json.dump(record, file, sort_keys=True, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
