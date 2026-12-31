"""Diagnostic Recover rollouts with the native pulse applied at a different torso point.

The force and schedule belong to the environment. Only an off-center probe adds
a moment. These experiments are separate from training, calibration and gate
evidence. Construct a new LocationPush after each reset.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .perturbation import external_push_force

LOCATIONS = ("center", "forward_torso", "rear_torso")

# Collision shapes on the actual push body. Exclude limb mounts, cosmetic
# meshes and even rigidly attached heads, tails and arms from the measurement.
_TRUNK = frozenset(
    {
        "torso",
        "torso_main",
        "ribcage",
        "belly",
        "breast_contact",
        "core_envelope",
        "thorax_collision",
        "pelvic_collision",
        "ribcage_contact",
        "torso_contact",
    }
)


def _lever_m(model: mujoco.MjModel, data: mujoco.MjData, body: int) -> float:
    """Half the shorter COM-to-surface distance along the trunk's local X axis.

    Cast inwards from beyond all the bounding spheres. Some trunks combine
    overlapping solids, so the outermost hit on each side defines the envelope.
    Equal levers isolate front vs back without changing the moment arm length.
    """
    geoms = [
        g for g in np.flatnonzero(model.geom_bodyid == body) if model.geom_contype[g] and model.geom(g).name in _TRUNK
    ]
    if not geoms:
        raise ValueError(f"No torso collision geometry on push body {model.body(body).name}")
    com = data.xipos[body]
    reach = 2 * max(np.linalg.norm(data.geom_xpos[g] - com) + model.geom_rbound[g] for g in geoms)
    forward = data.xmat[body].reshape(3, 3)[:, 0].copy()
    ends = []
    for direction in (forward, -forward):
        source = com - reach * direction
        extent = 0.0
        for g in geoms:
            kind = model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                hit = mujoco.mj_rayMesh(model, data, g, source, direction)
            else:
                hit = mujoco.mju_rayGeom(
                    data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g], source, direction, kind
                )
            if hit >= 0:
                extent = max(extent, float(reach - hit))
        if extent <= 0:
            raise ValueError("Torso geometry must extend on both sides of the push body's center of mass")
        ends.append(extent)
    return min(ends) / 2


class LocationPush:
    """Apply each scheduled world force at a body-fixed location.

    offset_m is relative to the push body's COM in its local body axes.
    origin_m and torque_nm record the world point and applied world torque
    about that COM for the last integrated substep, even between pulses.
    """

    def __init__(self, env: Any, location: str):
        if location not in LOCATIONS:
            raise ValueError(f"Unknown Recover push location {location!r}, expected one of {LOCATIONS}")
        self._env = env
        self._base = base = env.unwrapped
        if base._push_schedule_starts is None:
            raise ValueError("Reset a push-enabled Recover environment before selecting a location")
        self.location = location
        model = base.model
        self._body = body = int(base._push_root_body)
        self.body_name = str(model.body(body).name)
        root = int(model.body_weldid[body])
        joint = int(model.body_jntadr[root])
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Recover pushes require a free root or its welded torso")
        start = int(model.jnt_qposadr[joint]) + 3
        self._quat = slice(start, start + 4)
        self.offset_m = np.zeros(3)
        if location != "center":
            sign = 1 if location == "forward_torso" else -1
            self.offset_m[0] = sign * _lever_m(model, base.data, body)
        # The Compsognathus robot's massive core is welded to a massless
        # pelvis. A lever relative to the core COM needs rotation only.
        self._root_lever = self.offset_m.copy()
        while body != root:
            mujoco.mju_rotVecQuat(self._root_lever, self._root_lever.copy(), model.body_quat[body])
            body = int(model.body_parentid[body])
        self._sample()

    def _sample(self) -> None:
        data = self._base.data
        body = self._body
        # MuJoCo's position-stage arrays describe the last integrated
        # substep. qpos has already advanced to the start of the next one.
        self.origin_m = data.xipos[body] + data.xmat[body].reshape(3, 3) @ self.offset_m
        self.torque_nm = data.xfrc_applied[body, 3:].copy()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Return the environment's transition unchanged, preserving any recorder."""
        base = self._base
        result: tuple[np.ndarray, float, bool, bool, dict]
        if self.location == "center":
            result = self._env.step(action)
            self._sample()
            return result

        force = external_push_force(
            base._step_count,
            base._push_schedule_starts,
            base._push_schedule_directions,
            duration_steps=base._push_duration_steps,
            force_newtons=base._push_force_n,
        )
        if not np.any(force):
            result = self._env.step(action)
            self._sample()
            return result

        torque = base.data.xfrc_applied[self._body, 3:]
        original = torque.copy()
        had_hook = "_substep_probe_hook" in vars(base)
        previous = base._substep_probe_hook
        remaining = base.frame_skip
        arm = np.empty(3)

        def apply_moment() -> None:
            # Use live qpos even for the first substep of a new control tick.
            mujoco.mju_rotVecQuat(arm, self._root_lever, base.data.qpos[self._quat])
            torque[:] = original + np.cross(arm, force)

        def after_substep() -> None:
            nonlocal remaining
            if previous is not None:
                previous()
            remaining -= 1
            if remaining:
                apply_moment()

        base._substep_probe_hook = after_substep
        try:
            apply_moment()
            result = self._env.step(action)
            self._sample()
            return result
        finally:
            torque[:] = original
            if had_hook:
                base._substep_probe_hook = previous
            else:
                del base._substep_probe_hook
