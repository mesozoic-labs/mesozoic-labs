"""Keuppia levante in open water and the historical tabletop arm reference."""

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT

MODEL_ID = ModelId("keuppia_levante", "anatomical")
MODEL_PATH = MODEL_ID.asset_path(ENVIRONMENTS_ROOT)
