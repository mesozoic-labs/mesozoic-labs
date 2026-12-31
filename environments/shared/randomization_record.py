"""Training domain randomization, independent of any diagnostic stress suite."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

from .episode_physics import EPISODE_PHYSICS_ENV_KEYS, validate_episode_physics

SCHEMA = "mesozoic.training-randomization/v1"
DRAW_COLUMN = "domain_randomization"


def episode_draws(env: Any) -> dict[str, Any]:
    """Snapshot the applied quantities of one live worker without advancing any random stream."""
    factors = getattr(env, "episode_physics_factors", None) or {}
    draws = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in factors.items()}
    steps = getattr(env, "actuation_delay_steps", None)
    if steps is not None:
        draws["actuation_delay_s"] = round(steps * float(env.model.opt.timestep), 12)
    return draws


def nonnegative(value: Any) -> bool:
    """A finite, nonnegative JSON number. Booleans are never measurements."""
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def training_randomization(env: Mapping[str, Any]) -> dict[str, Any]:
    """Project resolved training kwargs into a small, explicit record. Never sample or alter the task."""
    configured: dict[str, Any] = {}
    try:
        physics = validate_episode_physics(**{key: env.get(key) for key in EPISODE_PHYSICS_ENV_KEYS})
        if physics:
            configured.update(
                (key, list(bounds)) for key in EPISODE_PHYSICS_ENV_KEYS if (bounds := getattr(physics, key)) is not None
            )
        delay, fixed = env.get("actuation_delay_range_s"), env.get("actuation_delay_eval_s")
        if delay is not None:
            if (
                not isinstance(delay, (tuple, list))
                or len(delay) != 2
                or not all(map(nonnegative, delay))
                or delay[1] < delay[0]
            ):
                raise ValueError("Invalid delay range")
            configured["actuation_delay_range_s"] = list(delay)
        if fixed is not None:
            if delay is None or not nonnegative(fixed):
                raise ValueError("Invalid evaluation delay")
            configured["actuation_delay_eval_s"] = fixed
        noise, evaluate = env.get("observation_noise_std"), env.get("observation_noise_eval", False)
        if not isinstance(evaluate, bool) or (evaluate and noise is None):
            raise ValueError("Invalid noise flag")
        if noise is not None:
            if (
                not isinstance(noise, Mapping)
                or not all(isinstance(name, str) and nonnegative(value) for name, value in noise.items())
                or not any(noise.values())
            ):
                raise ValueError("Invalid observation noise")
            configured.update(observation_noise_std=dict(noise), observation_noise_eval=evaluate)
    except (ValueError, TypeError, KeyError, OverflowError):
        # A report is never a validator for the trainer. A malformed archive is not evidence of 'off'.
        return {"schema": SCHEMA, "status": "unknown", "configured": {}}
    return {"schema": SCHEMA, "status": "enabled" if configured else "disabled", "configured": configured}
