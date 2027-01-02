"""Check Hold defaults across all supported models and both swimming entry points."""

import pytest

from environments.shared import swimmer_config
from environments.shared.config import load_stage_config
from environments.shared.motion.swimming import SPECIES
from environments.shared.species_names import curriculum_model_ids


@pytest.mark.parametrize("model", curriculum_model_ids(), ids=str)
def test_staged_hold_budget(model):
    assert load_stage_config(model, "hold")["curriculum_kwargs"]["timesteps"] == 11_000_000


@pytest.mark.parametrize("species", SPECIES)
def test_swimmer_hold_budget(species):
    assert swimmer_config.hold_timesteps(species) == 11_000_000


def test_hold_budget_comes_from_the_selected_species(tmp_path, monkeypatch):
    monkeypatch.setattr(swimmer_config, "_CONFIGS", tmp_path)
    config = swimmer_config._config_path(SPECIES[0])
    config.parent.mkdir(parents=True)
    config.write_text("[hold]\ntimesteps = 100\n")
    assert swimmer_config.hold_timesteps(SPECIES[0]) == 100
    config.write_text("")
    with pytest.raises(ValueError, match="Missing .*hold.timesteps"):
        swimmer_config.hold_timesteps(SPECIES[0])


@pytest.mark.parametrize("value", ["true", "0", "-5", "1.5", '"10"'])
def test_invalid_hold_budget(tmp_path, monkeypatch, value):
    monkeypatch.setattr(swimmer_config, "_CONFIGS", tmp_path)
    config = swimmer_config._config_path(SPECIES[0])
    config.parent.mkdir(parents=True)
    config.write_text(f"[hold]\ntimesteps = {value}\n")
    with pytest.raises(ValueError, match="positive integer"):
        swimmer_config.hold_timesteps(SPECIES[0])
