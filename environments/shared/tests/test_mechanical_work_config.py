"""Mechanical work is opt-in for each curriculum stage and behavior recipe."""

import shutil

import pytest

from environments.shared import train_behaviors
from environments.shared.config import read_stage_toml
from environments.shared.model_id import ModelId
from environments.shared.paths import REPOSITORY_ROOT

MODEL = ModelId("triceratops_horridus", "anatomical")


@pytest.fixture
def model_dir(tmp_path):
    directory = MODEL.path(tmp_path / "configs")
    shutil.copytree(MODEL.path(REPOSITORY_ROOT / "configs"), directory)
    (directory / "locomote.toml").write_text("[env]\nalive_bonus = 1.0\nmechanical_work_weight = 4.0\n")
    return directory


def test_recover_opts_in_independently_of_hold_and_shared_defaults(model_dir):
    (model_dir / "hold.toml").write_text("[env]\nalive_bonus = 1.0\nmechanical_work_weight = 4.0\n")
    (model_dir.parents[1] / "recover_defaults.toml").write_text(
        "[stage]\n[env]\nmechanical_work_weight = 3.0\n[curriculum]\n"
    )
    recovery = model_dir / "recover.toml"
    base = 'extends = {stage = "hold", tables = ["env"]}\nrecover_defaults = true\n'
    recovery.write_text(base)
    assert read_stage_toml(recovery)["env"] == {"alive_bonus": 1.0}
    recovery.write_text(base + "[env]\nmechanical_work_weight = 2.0\n")
    assert read_stage_toml(recovery)["env"]["mechanical_work_weight"] == 2.0


@pytest.mark.parametrize(
    "weights",
    ["{mechanical_work_weight = 3.0, alive_bonus = 1.5}", '[["mechanical_work_weight", 3.0], ["alive_bonus", 1.5]]'],
)
def test_follow_does_not_inherit_work_from_either_locomote_reward(model_dir, weights):
    parent = model_dir / "locomote.toml"
    parent.write_text(parent.read_text() + f'[commands]\nmode = "heading_and_speed"\nstand_weights = {weights}\n')
    follow = model_dir / "follow_direction.toml"
    base = 'extends = {stage = "locomote", tables = ["env", "commands"]}\n'
    follow.write_text(base)
    child = read_stage_toml(follow)
    assert child["env"] == {"alive_bonus": 1.0}
    assert child["commands"]["stand_weights"] == {"alive_bonus": 1.5}
    follow.write_text(base + "[commands.stand_weights]\nmechanical_work_weight = 2.0\n")
    assert read_stage_toml(follow)["commands"]["stand_weights"] == {"mechanical_work_weight": 2.0}


def test_behavior_recipe_uses_its_own_work_weight(tmp_path, monkeypatch, model_dir):
    monkeypatch.setattr(train_behaviors, "REPO_ROOT", tmp_path)
    recipe = model_dir / "recipe.toml"
    header = (
        '[behavior]\nname = "terrain"\nparent = "locomote"\n'
        'species = "triceratops_horridus"\nembodiment = "anatomical"\n'
    )
    recipe.write_text(header)
    assert train_behaviors.read_recipe(recipe, MODEL)[3] == {"alive_bonus": 1.0, "max_episode_steps": 2500}
    recipe.write_text(header + "[env]\nmechanical_work_weight = 2.0\n")
    assert train_behaviors.read_recipe(recipe, MODEL)[3]["mechanical_work_weight"] == 2.0
