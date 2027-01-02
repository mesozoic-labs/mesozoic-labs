"""Anatomy-scaled Hold diagnostics. These measurements never enter the reward or certification gate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from ..model_id import ModelId
from .reductions import check_settle

if TYPE_CHECKING:
    from ..base_env import BaseDinoEnv
    from .recorder import EpisodeTrace


def _check(name: str, value: float, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if not allow_zero and value == 0:
        raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class HoldScale:
    """Fixed reference dimensions from a land model's nominal home pose.

    Width is the horizontal separation of registered left and right foot
    sites, averaged over the fore and hind pairs on quadrupeds. Sole length
    is the physical fore-aft diameter of the registered pad, excluding
    separate digits. A single denominator is undefined for feet with no
    pad or unequal pad lengths. Root height uses the same world datum as
    the terrestrial work cost.
    """

    stance_width_m: float
    home_height_m: float
    body_weight_n: float
    sole_length_m: float | None = None

    def __post_init__(self) -> None:
        _check("stance_width_m", self.stance_width_m)
        _check("home_height_m", self.home_height_m)
        _check("body_weight_n", self.body_weight_n)
        if self.sole_length_m is not None:
            _check("sole_length_m", self.sole_length_m)

    @classmethod
    def from_env(cls, env: Any, model_id: ModelId) -> HoldScale:
        """Read an unrandomized model on scratch data without resetting the live episode."""
        import mujoco

        from ..species_registry import env_class
        from .morphology import Morphology

        base = getattr(env, "unwrapped", env)
        expected: type[BaseDinoEnv] = env_class(model_id)
        if not isinstance(base, expected):
            raise ValueError(f"Environment does not match {model_id}")
        model = base.model
        if not model.nkey:
            raise ValueError("Hold scaling requires a home keyframe")
        morphology = Morphology.from_env(base, model_id)
        home = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, home, base._reset_keyframe_id)
        mujoco.mj_forward(model, home)
        sites = {foot.label: home.site_xpos[foot.primary_site, :2] for foot in morphology.feet}
        pairs: tuple[tuple[str, str], ...]
        if sites.keys() == {"r", "l"}:
            pairs = (("r", "l"),)
        elif sites.keys() == {"fr", "fl", "rr", "rl"}:
            pairs = (("fr", "fl"), ("rr", "rl"))
        else:
            raise ValueError("Hold scaling requires bilateral foot pairs")
        widths = [float(np.linalg.norm(sites[right] - sites[left])) for right, left in pairs]
        for width in widths:
            _check("home pair width", width)

        lengths = {
            2 * float(model.geom_size[foot.sole_geom, foot.sole_forward_axis]) if foot.sole_geom >= 0 else None
            for foot in morphology.feet
        }
        return cls(
            stance_width_m=sum(widths) / len(widths),
            home_height_m=float(home.xpos[morphology.root_body, 2]),
            body_weight_n=morphology.body_weight_n,
            sole_length_m=lengths.pop() if len(lengths) == 1 else None,
        )

    def normalize(self, *, slip_m: float, drift_m: float, work_j: float) -> dict[str, float | None]:
        """Scale loaded travel, horizontal root displacement and absolute work in one window.

        Values are percentages. Compare equal-duration windows and preserve
        the original SI measurements alongside these ratios.
        """
        for name, value in (("slip_m", slip_m), ("drift_m", drift_m), ("work_j", work_j)):
            _check(name, value, allow_zero=True)
        return {
            "slip_pct_stance": 100 * slip_m / self.stance_width_m,
            "slip_pct_sole": None if self.sole_length_m is None else 100 * slip_m / self.sole_length_m,
            "drift_pct_height": 100 * drift_m / self.home_height_m,
            "work_pct_body_weight_height": 100 * work_j / (self.body_weight_n * self.home_height_m),
        }


def loaded_travel(trace: EpisodeTrace, *, settle_steps: int) -> dict[str, float]:
    """Integrate the recorder's force-weighted contact speed separately for each foot.

    Supply a completed Hold episode recorded with record_slip(). The
    caller checks the task's expected horizon. Settling starts at reset,
    Hold follows it, and late Hold is the last half of Hold (rounded down
    to whole steps). Each result in meters takes the largest foot total
    within its window. The winning foot can change, so the phase maxima
    need not sum to the full episode maximum.

    A NaN denotes an unloaded substep. Check the recorded support duty
    before excluding those samples to prevent missing data appearing as
    zero travel.
    """
    settle = check_settle(settle_steps)
    late_steps = (trace.length - settle) // 2
    if trace.terminated or settle == 0 or late_steps < 1:
        raise ValueError("Hold travel requires a complete episode with settling and at least two Hold steps")
    _check("dt", trace.dt)
    if trace.frame_skip < 1 or trace.n_feet < 1 or trace.leg_slip_speed is None:
        raise ValueError("Expected recorded foot slip at each physics substep")
    speed = np.asarray(trace.leg_slip_speed, dtype=np.float64)
    if speed.shape != (trace.length, trace.frame_skip, trace.n_feet):
        raise ValueError("Slip samples must match the recorded steps, substeps and feet")
    if np.isinf(speed).any() or (speed < 0).any():
        raise ValueError("Slip speed must be finite and nonnegative when loaded")
    if not np.array_equal(np.isfinite(speed).mean(axis=1), trace.leg_down_frac):
        raise ValueError("Slip samples disagree with the recorded loaded fraction")

    def maximum(window: np.ndarray) -> float:
        if not np.isfinite(window).any(axis=(0, 1)).all():
            raise ValueError("Cannot report loaded travel for a foot with no loaded samples in a window")
        return float(np.nansum(window, axis=(0, 1)).max() * (trace.dt / trace.frame_skip))

    return {
        "settle_loaded_slip_m": maximum(speed[:settle]),
        "hold_loaded_slip_m": maximum(speed[settle:]),
        "late_loaded_slip_m": maximum(speed[-late_steps:]),
        "total_loaded_slip_m": maximum(speed),
    }


def actuator_work(trace: EpisodeTrace, *, settle_steps: int) -> float:
    """Absolute Hold work in joules when the reward did not collect it.

    Integrate power at the physics frequency using the same definition as
    mechanical_work.absolute_work_j. Take absolute values before summing
    so opposite actuator torques or a mid-step reversal cannot cancel.
    """
    start = check_settle(settle_steps)
    force, velocity = trace.actuator_force_substep, trace.actuator_velocity_substep
    if (
        force is None
        or velocity is None
        or force.ndim != 3
        or force.shape != velocity.shape
        or force.shape[:2] != (trace.length, trace.frame_skip)
        or not force.size
        or start >= trace.length
        or trace.terminated
    ):
        raise ValueError("Hold work requires a complete window of actuator samples")
    _check("dt", trace.dt)
    work = float(np.abs(force[start:] * velocity[start:]).sum()) * trace.dt / trace.frame_skip
    _check("work_j", work, allow_zero=True)
    return work
