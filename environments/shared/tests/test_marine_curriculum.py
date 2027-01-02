"""Exercise managed publication, ancestry and Drive with controlled PPO outcomes."""

import json
from dataclasses import replace

import pytest

from environments.shared import swimmer_config
from environments.shared.behaviors import STANDARD_BEHAVIORS, predecessor
from environments.shared.file_io import atomic_write_json, sha256_hex
from environments.shared.model_id import ModelId
from environments.shared.motion import marine_plant, swim_gate
from environments.shared.tests.test_swim_gate import _successful_pairs
from notebook_support.drive_summary import scan_logs
from notebook_support.sb3 import marine_curriculum as curriculum
from notebook_support.sb3 import marine_training
from notebook_support.sb3.session import TrainingConfig


@pytest.fixture
def model():
    return ModelId(swimmer_config.FIN, "anatomical")


@pytest.fixture
def launch(tmp_path, monkeypatch):
    def fake_train(root, logs, config, *, output, reset_timesteps, **kwargs):
        previous = predecessor(config.behavior)
        assert bool(previous) == reset_timesteps
        assert config.run_kind == "screen"
        assert config.mode == "train"
        assert bool(config.checkpoint_path) == bool(previous)
        output.mkdir(parents=True)
        policy = output / f"{config.behavior}.zip"
        policy.write_bytes(f"{config.species}:{config.behavior}:{config.seed}".encode())
        settings = {
            "species": config.species,
            "embodiment": config.embodiment,
            "behavior": config.behavior,
            "seed": config.seed,
            "initial_decisions": 0,
            "parent_behavior": previous,
            "reset_num_timesteps": reset_timesteps,
            "parent_checkpoint_sha256": sha256_hex(config.checkpoint_path) if previous else None,
            "plant": marine_plant.current_plant(config.species),
        }
        atomic_write_json(output / "settings.json", settings)
        atomic_write_json(output / "progress.json", {"state": "complete", "total_decisions": 5120})
        (output / "reports").mkdir()
        selected = {"checkpoint": str(policy), "checkpoint_sha256": sha256_hex(policy)}
        atomic_write_json(output / "reports" / "summary.json", {"screen_only": True, "selected": selected})
        return output

    monkeypatch.setattr(marine_training, "train", fake_train)
    monkeypatch.setattr(swim_gate, "_evaluate_starts", _successful_pairs)

    def execute(config):
        parent = curriculum.resolve(tmp_path, config)
        return curriculum.train(tmp_path, tmp_path, config, parent=parent, in_colab=False)

    return execute


def config(model, behavior="hold", **settings):
    return TrainingConfig(**model.record(), behavior=behavior, total_timesteps=5120, eval_workers=1, **settings)


@pytest.mark.parametrize("species", swimmer_config.SPECIES)
def test_four_stage_handoff_and_drive_scan(species, launch, tmp_path):
    model = ModelId(species, "anatomical")
    previous = None
    for index, behavior in enumerate(STANDARD_BEHAVIORS, 1):
        request = config(model, behavior, run_id=f"seed42-{index}")
        if previous:
            assert curriculum.resolve(tmp_path, request) == previous
            request = replace(request, trunk_from=previous.name)
        run = launch(request)
        assert run == model.path(tmp_path) / "ppo" / request.run_id
        assert (run / f"stages/{index:02d}_{behavior}/settings.json").is_file()
        assert (run / "reports/summary.md").is_file()
        record = curriculum.verify(run, model, behavior)
        assert record["passed"] and not record["replicated"]
        assert record["certification_status"] == "provisional"
        assert record["checkpoint_sha256"] == sha256_hex(run / "policy.zip")
        if previous:
            assert record["parent"]["checkpoint_sha256"] == sha256_hex(previous / "policy.zip")
        previous = run
    scan = scan_logs(tmp_path)
    assert not scan.rows and not scan.screens and not scan.quarantined
    assert [row["behavior"] for row in scan.marine_certifications] == list(STANDARD_BEHAVIORS)
    assert all(row["panel_passed"] for row in scan.marine_certifications)
    # Tampering with a grandparent invalidates its entire descendant chain.
    (previous.parent / "seed42-1/policy.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        curriculum.verify(previous, model, "follow_direction")
    assert len(scan_logs(tmp_path).quarantined) == 4


def test_auto_skips_invalid_siblings_and_checks_model_plant_and_behavior(launch, model, tmp_path, monkeypatch):
    run = launch(config(model, run_id="good"))
    child = config(model, "recover")
    (run.parent / "zzz-incomplete").mkdir()
    (run.parent / "zzz-link").symlink_to(run)
    assert curriculum.resolve(tmp_path, child) == run
    for invalid in (
        replace(child, species="keuppia_levante"),
        replace(child, behavior="locomote"),
        replace(child, trunk_from="zzz-link"),
        replace(child, trunk_from="zzz-incomplete"),
    ):
        with pytest.raises(ValueError):
            curriculum.resolve(tmp_path, invalid)
    monkeypatch.setattr(marine_plant, "current_plant", lambda _: {"sha256": "0" * 64})
    with pytest.raises(ValueError, match="requires a certified hold"):
        curriculum.resolve(tmp_path, child)


@pytest.mark.parametrize("change", ["outcome", "marker", "selection", "screen"])
def test_corrupt_evidence_cannot_unlock_a_behavior(launch, model, tmp_path, change):
    run = launch(config(model))
    cert = run / "certification.json"
    data = json.loads(cert.read_text())
    marker = json.loads((run / "run.json").read_text())
    if change == "marker":
        marker["seed"] += 1
    elif change == "outcome":
        data["gate"]["pairs"][0]["1ms"]["is_success"] = False
    elif change == "selection":
        data["selection_seeds"] = [swim_gate.SEEDS[0]]
    else:
        data["run_kind"] = marker["run_kind"] = "screen"
    atomic_write_json(cert, data)
    atomic_write_json(run / "run.json", {**marker, "certificate_sha256": sha256_hex(cert)})
    with pytest.raises(ValueError, match="requires a certified hold"):
        curriculum.resolve(tmp_path, config(model, "recover"))


def test_one_missed_pair_is_a_reported_failure(launch, model, tmp_path, monkeypatch):
    def fail_one(*args, **kwargs):
        pairs = _successful_pairs(*args, **kwargs)
        pairs[0]["2ms"]["is_success"] = pairs[0]["passed_both"] = False
        return pairs

    monkeypatch.setattr(swim_gate, "_evaluate_starts", fail_one)
    run = launch(config(model))
    assert not curriculum.verify(run, model, "hold")["passed"]
    assert not (run / "policy.zip").exists()
    assert not scan_logs(tmp_path).marine_certifications[0]["panel_passed"]
    with pytest.raises(ValueError, match="requires a certified hold"):
        curriculum.resolve(tmp_path, config(model, "recover", trunk_from=run.name))


def test_replication_requires_distinct_seeds_same_recipe_and_parent(launch, model):
    first = launch(config(model, seed=1))
    launch(config(model, seed=2, checkpoint_every=0))
    launch(config(model, seed=3, eval_seeds="8006"))
    duplicate = curriculum.verify(launch(config(model, seed=1)), model, "hold")
    assert duplicate["passing_seeds"] == [1] and not duplicate["replicated"]
    second = launch(config(model, seed=4))
    result = curriculum.verify(second, model, "hold")
    assert result["passing_seeds"] == [1, 4] and result["replicated"]
    assert result["certification_status"] == "replicated"
    launch(config(model, "recover", seed=8, trunk_from=first.name))
    child = launch(config(model, "recover", seed=9, trunk_from=second.name))
    assert not curriculum.verify(child, model, "recover")["replicated"]


@pytest.mark.parametrize(
    "settings",
    [
        {"trunk_from": "../escape"},
        {"run_id": "../escape"},
        {"run_id": "same", "trunk_from": "same"},
        {"seed": swim_gate.SEEDS[0]},
        {"eval_seeds": str(swim_gate.SEEDS[-1])},
        {"allow_plant_change": True},
        {"checkpoint_path": "archive.zip"},
        {"run_kind": "screen"},
    ],
)
def test_reject_bypasses(model, settings):
    with pytest.raises(ValueError):
        curriculum.validate(config(model, "recover", **settings))


def test_swimmer_recipe_extensions(tmp_path, monkeypatch, model):
    monkeypatch.setattr(swimmer_config, "_CONFIGS", tmp_path)
    folder = model.path(tmp_path)
    folder.mkdir(parents=True)
    (folder / "swim.toml").write_text("[recover]\ntimesteps=10240\ncertification_seeds=3\n")
    assert swimmer_config.timestep_budget(model.species, "recover", None) == 10240
    assert swimmer_config.certification_seeds(model.species, "recover") == 3
    assert swimmer_config.timestep_budget(model.species, "locomote", None) == 5120
    assert swimmer_config.certification_seeds(model.species, "locomote") == 2


def test_reviewed_records_recount_only_published_verified_seeds(launch, model, tmp_path, monkeypatch):
    from environments.shared import species_catalog

    monkeypatch.setattr(species_catalog, "REPOSITORY_ROOT", tmp_path)
    stages = species_catalog._swimming_stages(model)

    def results(*runs):
        paths = [(run / "certification.json").relative_to(tmp_path).as_posix() for run in runs]
        return species_catalog._swimming_results(model, paths, stages)

    first = launch(config(model, seed=1))
    second = launch(config(model, seed=2))
    child = launch(config(model, "recover", trunk_from=second.name))
    with pytest.raises(species_catalog.CatalogError, match="prerequisite"):
        results(first, child)
    assert results(second)[0]["deliverables"][0]["certification_status"] == "provisional"
    rows = results(child, first, second)
    assert [r["deliverables"][0]["replication_count"] for r in rows] == [1, 2, 2]
    assert rows[-1]["deliverables"][0]["certification_status"] == "replicated"
    assert rows[0]["provenance"]["model_revision_status"] == "current"
    monkeypatch.setattr(marine_plant, "current_plant", lambda _: {"sha256": "1" * 64})
    assert results(first)[0]["provenance"]["model_revision_status"] == "historical"
    (first / "certification.json").write_text("{}")
    with pytest.raises(species_catalog.CatalogError):
        results(first)
