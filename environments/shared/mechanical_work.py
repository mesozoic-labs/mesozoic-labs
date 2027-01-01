"""Mechanical work shared by terrestrial and swimming rewards."""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mujoco


def validate_work_weight(value: float) -> float:
    """A zero price leaves both reward and work collection off."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("mechanical_work_weight must be a finite nonnegative number")
    return float(value)


def absolute_work_j(data: mujoco.MjData, timestep: float) -> float:
    """Sum absolute actuator power before integrating one physics substep."""
    return float(abs(data.actuator_force * data.actuator_velocity).sum()) * timestep


def work_penalty(work_j: float, weight: float, reference_j: float, *, cap: float = 0.12) -> float:
    """Return a capped reward deduction for one control interval."""
    if not math.isfinite(reference_j) or reference_j <= 0:
        raise ValueError("Mechanical work requires a positive finite energy reference")
    return -min(weight * work_j / reference_j, cap)
