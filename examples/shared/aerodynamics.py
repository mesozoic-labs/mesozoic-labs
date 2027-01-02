"""Quasi-steady wing loads for free-flight examples, in SI units."""

from dataclasses import dataclass
from math import hypot, isfinite

import mujoco
import numpy as np


@dataclass(frozen=True)
class Wing:
    """One panel. Its site defines the centre of pressure and axes (+X forward, +Z dorsal)."""

    site: str
    area_m2: float
    lift_slope: float
    lift_limit: float
    profile_drag: float
    induced_drag: float

    def __post_init__(self) -> None:
        values = (self.area_m2, self.lift_slope, self.lift_limit, self.profile_drag, self.induced_drag)
        if not all(isfinite(x) and x >= 0 for x in values) or min(values[:3]) == 0:
            raise ValueError("Expected positive area and lift parameters and nonnegative drag")

    def force(self, velocity: np.ndarray, density: float) -> np.ndarray:
        """Newtons in the site frame, given the site's velocity relative to air.

        Use the chord-normal plane only. Lift is perpendicular to motion and drag
        opposes it. A bounded normal response fades into broadside drag at high
        incidence. This continuation is a guard outside the shallow glide regime.
        """
        u, w = float(velocity[0]), float(velocity[2])
        speed = hypot(u, w)
        if not speed:
            return np.zeros(3)
        sine, cosine = -w / speed, u / speed
        normal = max(-self.lift_limit, min(self.lift_limit, self.lift_slope * sine))
        lift = normal * cosine
        # Below the lift limit use a parabolic drag polar. Beyond it transfer
        # the excess incidence into pressure drag, including at zero chord speed.
        excess = max(0.0, abs(sine) - self.lift_limit / self.lift_slope)
        drag = self.profile_drag + self.induced_drag * lift**2 + excess * abs(normal)
        scale = 0.5 * density * self.area_m2 * speed**2
        return scale * np.array([lift * sine - drag * cosine, 0.0, lift * cosine + drag * sine])


class Air:
    """Apply wing loads at moving MuJoCo sites in uniform air.

    Supply wind with model.opt.wind (world m/s). Leave MuJoCo's native fluid
    model off. Each step preserves other externally applied loads.
    """

    def __init__(self, model: mujoco.MjModel, wings: tuple[Wing, ...], *, density: float = 1.225):
        if not isfinite(density) or density < 0:
            raise ValueError("Air density must be finite and nonnegative")
        if model.opt.density or model.opt.viscosity:
            raise ValueError("Disable native MuJoCo fluid forces when using wing loads")
        if model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError("Split stepping does not support RK4")
        self.model = model
        self.density = density
        self.sites = [(model.site(wing.site).id, wing) for wing in wings]
        self._loads = np.zeros(model.nv)

    @property
    def generalized_force(self) -> np.ndarray:
        """Wing contribution to the last step, in the model's velocity coordinates."""
        return self._loads.copy()

    def step(self, data: mujoco.MjData) -> None:
        """Evaluate each site's pose and spatial velocity at the start of this physics step."""
        model = self.model
        mujoco.mj_step1(model, data)
        self._loads.fill(0)
        velocity = np.empty(6)
        for site, wing in self.sites:
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            rotation = data.site_xmat[site].reshape(3, 3)
            relative = rotation.T @ (velocity[3:] - model.opt.wind)
            force = rotation @ wing.force(relative, self.density)
            mujoco.mj_applyFT(
                model, data, force, np.zeros(3), data.site_xpos[site], model.site_bodyid[site], self._loads
            )
        external = data.qfrc_applied.copy()
        data.qfrc_applied += self._loads
        try:
            mujoco.mj_step2(model, data)
        finally:
            data.qfrc_applied[:] = external
