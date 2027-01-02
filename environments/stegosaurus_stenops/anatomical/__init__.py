"""Specimen-scale Stegosaurus stance and locomotion reference."""

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT

MODEL_ID = ModelId("stegosaurus_stenops", "anatomical")
MODEL_PATH = MODEL_ID.asset_path(ENVIRONMENTS_ROOT)
