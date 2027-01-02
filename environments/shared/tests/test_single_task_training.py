"""Run one real PPO rollout via the Colab cells and verify the saved screen."""

import json

import pytest

from environments.shared.motion import ppo
from environments.shared.species_names import require_model_id

from .test_marine_notebook import FINISH, OPEN, REPORT, _run, _select

pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize(
    ("species", "behavior", "budget"),
    [
        ("stegosaurus_stenops", "locomote", 168),
        ("quetzalcoatlus_northropi", "glide", 800),
    ],
)
def test_notebook_screen_round_trip(tmp_path, species, behavior, budget):
    ns = dict(repo_root=tmp_path, IN_COLAB=False)
    session = _select(
        ns,
        SPECIES=species,
        BEHAVIOR=behavior,
        TOTAL_TIMESTEPS=str(budget),
        USE_GOOGLE_DRIVE=False,
        AUTO_DISCONNECT=False,
    )
    _run(ns, OPEN, REPORT, FINISH)
    run = session.run_dir
    assert run.parent == tmp_path / "logs" / species / "anatomical" / "ppo_screen"
    assert json.loads((run / "run.json").read_text()) == {
        "species": species,
        "embodiment": "anatomical",
        "behavior": behavior,
        "algorithm": "PPO",
        "run_kind": "screen",
        "seed": 42,
        "steps": budget,
    }
    assert ns["EVALUATION"]["metrics"] == json.loads((run / "evaluation.json").read_text())
    assert (run / "policy.zip").is_file() and (run / "observation.pkl").is_file()


def test_evaluation_refuses_wrong_model_before_loading_policy(tmp_path):
    flight = require_model_id("quetzalcoatlus_northropi", "anatomical")
    (tmp_path / "run.json").write_text(json.dumps({"species": "stegosaurus_stenops", "embodiment": "anatomical"}))
    with pytest.raises(ValueError, match="inconsistent screen"):
        ppo.evaluate(flight, tmp_path)
