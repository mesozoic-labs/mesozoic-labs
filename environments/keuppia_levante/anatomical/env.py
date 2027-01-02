"""Gymnasium entry point for Keuppia levante."""

from environments.shared.motion.swimming import SwimmingEnv

from . import MODEL_ID, MODEL_PATH


class KeuppiaLevanteAnatomicalEnv(SwimmingEnv):
    """Use the shared open-water controls with this species' plant."""

    embodiment = MODEL_ID.embodiment
    MODEL_PATH = MODEL_PATH

    def __init__(self, behavior: str = "locomote", **kwargs):
        super().__init__(MODEL_ID.species, behavior, **kwargs)
