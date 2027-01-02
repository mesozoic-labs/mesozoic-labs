"""Scripted and learned swimming for an 8 m Nanaimoteuthis haggarti."""

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT

MODEL_ID = ModelId("nanaimoteuthis_haggarti", "anatomical")
MODEL_PATH = MODEL_ID.asset_path(ENVIRONMENTS_ROOT)
ACTION_NAMES = ("left_flap", "left_pitch", "right_flap", "right_pitch")
