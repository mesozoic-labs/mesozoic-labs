"""Isolated diagnostics on one disposable land environment, after plant validation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..episode_physics import EPISODE_PHYSICS_ENV_KEYS, animal_bodies, payload_body, position_servos
from ..episode_start import feature_stream
from ..model_id import ModelId
from ..observation_noise import observation_layout
from .robot_load_replay import add_replay_payload

_TRICERATOPS = ModelId("triceratops_horridus", "robot")
_JOINT_ZERO_STREAM = 0xF0110A


def joint_zero_offsets(seed: int, count: int, degrees: float) -> np.ndarray:
    """The same signed unit draws at every amplitude, in actuator order, returned in radians."""
    return feature_stream(None, seed, _JOINT_ZERO_STREAM).uniform(-1.0, 1.0, count) * math.radians(degrees)


def _joint_zero(env: Any, degrees: float, offsets: np.ndarray) -> None:
    """Simulate a zero error at the encoder and servo, leaving physical joint and contact data intact."""
    import mujoco

    model = env.model
    joints = model.actuator_trnid[:, 0]
    if not (
        position_servos(model).size == model.nu
        and np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        and np.all(model.actuator_gear[:, 0] == 1)
        and np.unique(joints).size == model.nu
        and np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
        and observation_layout(env)[0] == ("joint_position", model.nq - 7)
    ):
        raise ValueError("Joint-zero diagnostics require direct hinge servos and joint positions first")
    # The observation omits the free joint. Passive joints have no encoder offset.
    channels = model.jnt_qposadr[joints] - 7
    lower, upper = model.actuator_ctrlrange.T
    begin, reset, observe, scale = env._begin_episode, env._reset_episode_state, env._get_obs, env._scale_action

    def start(seed: int | None) -> None:
        if seed is None:
            raise ValueError("Joint-zero diagnostics need explicit reset seeds")
        begin(seed)
        offsets[:] = joint_zero_offsets(seed, model.nu, degrees)

    def reset_targets() -> None:
        reset()
        # Prime the delay line from the biased keyframe target on the first step.
        env.data.ctrl[:] = np.clip(env.data.ctrl + offsets, lower, upper)

    def indicated() -> np.ndarray:
        obs: np.ndarray = observe()
        obs[channels] -= offsets
        return obs

    def commanded(action: np.ndarray) -> np.ndarray:
        return np.asarray(np.clip(scale(action) + offsets, lower, upper))

    env._begin_episode = start
    env._reset_episode_state = reset_targets
    env._get_obs = indicated
    env._scale_action = commanded


def configure_physics(env: Any, model_id: ModelId, kwargs: dict[str, Any], change: dict[str, float]) -> np.ndarray:
    """Install one change using the existing reset machinery. Always preserve the model's evaluation role."""
    if env.training_rollouts or len(change) > 1:
        raise ValueError("Use one intervention at a time on a fresh evaluation environment")
    offsets = np.zeros(env.model.nu if model_id == _TRICERATOPS else 0)
    if not change:
        return offsets
    field, value = next(iter(change.items()))
    if field in ("friction", "mass_scale"):
        ranges = {key: kwargs.get(key) for key in EPISODE_PHYSICS_ENV_KEYS}
        if field == "friction":
            ranges["randomize_friction"] = (value, value)
        else:
            if ranges["randomize_body_mass_scale"] is not None:
                raise ValueError("Cannot replace existing mass draws with the fixed mass scale")
            # The total-mass training switch is inactive during evaluation. A fixed per-body
            # multiplier scales mass and inertia together, preserving the centre of mass.
            ranges["randomize_body_mass_scale"] = (value, value)
        env._configure_episode_physics(**ranges)
    elif field == "delay_ms" and model_id.embodiment == "robot":
        seconds = value / 1000
        env._configure_actuation_delay((seconds, seconds), seconds)
    elif field == "payload_kg" and model_id == _TRICERATOPS:
        add_replay_payload(env, value)
    elif field == "joint_zero_deg" and model_id == _TRICERATOPS:
        _joint_zero(env, value, offsets)
    else:
        raise ValueError(f"Unsupported robustness setting {field} for {model_id}")
    return offsets


def physics_draw(env: Any, change: dict[str, float], offsets: np.ndarray) -> dict[str, Any]:
    """Check what reached MuJoCo and separate fixed interventions from the underlying random draws."""
    factors = dict(env.episode_physics_factors or {})
    if env.training_rollouts or factors.get("total_mass_scale", 1) != 1 or factors.get("payload_kg", 0) != 0:
        raise ValueError("Expected evaluation physics with no training mass or payload draws")
    model = env.model
    geoms = np.union1d(env._static_floor_geoms(), env._randomized_friction_geoms())
    friction = float(model.geom_friction[geoms[0], 0])
    if (
        friction != factors.get("friction", friction)
        or friction != change.get("friction", friction)
        or not np.all(model.geom_friction[geoms, 0] == friction)
    ):
        raise ValueError("Floor or sole friction differs from the requested coefficient")
    delay = env.actuation_delay_steps or 0
    delay_ms = delay * float(model.opt.timestep) * 1000
    if not math.isclose(delay_ms, change.get("delay_ms", delay_ms), abs_tol=1e-9):
        raise ValueError("Actuation delay differs from the requested delay")

    bodies = animal_bodies(model)
    mass_scale = change.get("mass_scale", 1.0)
    if "mass_scale" in change and not np.all(factors.pop("body_mass_scale", None) == mass_scale):
        raise ValueError("Body mass factors differ from the requested scale")
    scales = factors.get("body_mass_scale", np.ones(len(bodies))) * mass_scale
    with env.nominal_physics():
        mass = model.body_mass[bodies] * scales
        inertia = model.body_inertia[bodies] * scales[:, None]
    kg = change.get("payload_kg", 0.0)
    if kg:
        index = int(np.flatnonzero(bodies == payload_body(model))[0])
        inertia[index] *= (mass[index] + kg) / mass[index]
        mass[index] += kg
    if not (
        np.allclose(model.body_mass[bodies], mass, rtol=1e-12, atol=1e-12)
        and np.allclose(model.body_inertia[bodies], inertia, rtol=1e-12, atol=1e-12)
        and math.isclose(float(model.body_subtreemass[bodies[0]]), float(mass.sum()), rel_tol=1e-12)
    ):
        raise ValueError("Applied body mass or inertia differs from the planned load")
    return {
        **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in factors.items()},
        "friction": friction,
        "mass_scale": mass_scale,
        "payload_kg": kg,
        "total_mass_kg": float(model.body_subtreemass[bodies[0]]),
        "delay_steps": int(delay),
        "physics_dt_s": float(model.opt.timestep),
        "delay_ms": delay_ms,
        "joint_zero_deg": change.get("joint_zero_deg", 0.0),
        "joint_zero_offsets_rad": offsets.tolist(),
        "observation_noise": env.observation_noise_active,
    }
