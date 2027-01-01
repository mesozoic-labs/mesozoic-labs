"""Starting state, wing parameters and scripted flight for the Quetzalcoatlus experiment."""

from pathlib import Path

import mujoco
import numpy as np

from examples.shared.aerodynamics import Air, Wing

MODEL_PATH = Path(__file__).with_name("model.xml")
WINGS = tuple(
    Wing(f"{side}_center", area_m2=3.6, lift_slope=5.0, lift_limit=1.2, profile_drag=0.04, induced_drag=0.03)
    for side in ("l", "r")
)
SPEED_M_S = 24.0
INCIDENCE_RAD = 0.08
DURATION_S = 4.0


def start(model: mujoco.MjModel, data: mujoco.MjData, *, incidence: float = INCIDENCE_RAD) -> None:
    """Start level, with extended wings. Only actuator targets differ between trials."""
    mujoco.mj_resetData(model, data)
    data.qvel[0] = SPEED_M_S
    for side in ("l", "r"):
        data.actuator(f"{side}_incidence").ctrl[0] = incidence
    mujoco.mj_forward(model, data)


def motion(model: mujoco.MjModel, fps: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Sample the level-start scripted glide, including both endpoints, for Blender or a viewer."""
    data = mujoco.MjData(model)
    air = Air(model, WINGS)
    start(model, data)
    dt = model.opt.timestep
    if fps < 1 or not np.isclose(round(DURATION_S / dt) * dt, DURATION_S):
        raise ValueError("Use a positive frame rate and a timestep dividing the trial")
    times = np.arange(round(fps * DURATION_S) + 1) / fps
    poses = np.empty((len(times), model.nq))
    previous = data.qpos.copy()
    velocity = np.empty(model.nv)
    tick = 0
    for frame, time in enumerate(times):
        while tick * dt < time - 1e-10:
            previous[:] = data.qpos
            air.step(data)
            tick += 1
        poses[frame] = data.qpos
        # At 24 Hz most frames fall between the 2 ms physics steps. Use
        # MuJoCo's tangent space so the free joint stays a unit quaternion.
        mujoco.mj_differentiatePos(model, velocity, dt, previous, data.qpos)
        mujoco.mj_integratePos(model, poses[frame], velocity, time - tick * dt)
    if data.warning.number.any() or not np.isfinite(poses).all() or not np.isclose(data.time, DURATION_S):
        raise RuntimeError("Unstable glide while exporting motion")
    return times, poses
