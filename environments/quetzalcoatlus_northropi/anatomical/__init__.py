"""Gliding flight of Quetzalcoatlus northropi."""

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT

MODEL_ID = ModelId("quetzalcoatlus_northropi", "anatomical")
MODEL_PATH = MODEL_ID.asset_path(ENVIRONMENTS_ROOT)
