"""Gymnasium task for controlling a shallow glide."""

import gymnasium as gym
import mujoco
import numpy as np

from environments.shared.motion.aerodynamics import Air

from .glide import DURATION_S, INCIDENCE_RAD, MODEL_PATH, SPEED_M_S, WINGS, start

DECISION_S = 0.05
MAX_BANK_DEG = 5.0


class GlidePlant:
    """The same model, reset and wing controls for the legacy pilot and aerial tasks."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.air = Air(self.model, WINGS)
        self._pitch = [self.model.actuator(f"{side}_incidence").id for side in ("l", "r")]
        self._substeps = round(DECISION_S / self.model.opt.timestep)

    def start(self, bank: float) -> None:
        start(self.model, self.data)
        half_angle = np.radians(bank) / 2
        self.data.qpos[3:5] = np.cos(half_angle), np.sin(half_angle)
        mujoco.mj_forward(self.model, self.data)

    def advance(self, action) -> np.ndarray:
        commands = np.asarray(action, dtype=float)
        if commands.shape != (2,) or not np.all(np.abs(commands) <= 1):
            raise ValueError("Expected two finite pitch commands in [-1, 1]")
        self.data.ctrl[self._pitch] = INCIDENCE_RAD * (1 + commands)
        for _ in range(self._substeps):
            self.air.step(self.data)
        mujoco.mj_forward(self.model, self.data)
        return commands


class GlideEnv(gym.Env):
    """Recover a level attitude and track a forward, slowly descending velocity.

    Actions adjust the left and right pitch targets independently about the
    scripted setting. At a level start, zero action reproduces the reference.
    """

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(self) -> None:
        self.plant = GlidePlant()
        self.model, self.data, self.air = self.plant.model, self.plant.data, self.plant.air
        self._active = False
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        # Absolute heading matters for a glide along +X. Omit the root position.
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.model.nq - 3 + self.model.nv,), dtype=np.float32)

    def _observe(self) -> tuple[np.ndarray, dict]:
        body = self.data.body("torso")
        center = body.subtree_com
        obs = np.concatenate((self.data.qpos[3:], self.data.qvel)).astype(np.float32)
        info = {
            "forward_m": float(center[0]),
            "lateral_m": float(center[1]),
            "altitude_m": float(center[2]),
        }
        return obs, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._active = False
        options = options or {}
        if options.keys() - {"bank_deg"}:
            raise ValueError("Only bank_deg is supported")
        bank = float(options.get("bank_deg", self.np_random.uniform(-MAX_BANK_DEG, MAX_BANK_DEG)))
        if not -MAX_BANK_DEG <= bank <= MAX_BANK_DEG:
            raise ValueError(f"bank_deg must be within ±{MAX_BANK_DEG}")
        self.plant.start(bank)
        self._steps = 0
        self._active = True
        return self._observe()

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before starting a glide")
        action = self.plant.advance(action)
        self._steps += 1
        obs, info = self._observe()
        if self.data.warning.number.any() or not np.isfinite(obs).all():
            self._active = False
            raise RuntimeError("Unstable glide simulation")

        # Reward tracking the flight path, not merely trading forward speed for height.
        mujoco.mj_subtreeVel(self.model, self.data)
        body = self.data.body("torso")
        error = body.subtree_linvel - [SPEED_M_S, 0.0, -1.7]
        upright = body.xmat[8]
        cost = (error @ error) / 4.0 + 10.0 * (1.0 - upright) + 0.05 * (action @ action)
        terminated = bool(upright < np.cos(np.pi / 4) or body.subtree_linvel[0] < 15.0 or info["altitude_m"] <= 0)
        truncated = self._steps >= round(DURATION_S / DECISION_S)
        self._active = not (terminated or truncated)
        return obs, (0.0 if terminated else float(np.exp(-cost))), terminated, truncated, info


class QuetzalcoatlusNorthropiAnatomicalEnv(GlideEnv):
    """Gymnasium registration for the existing shallow glide task."""

    embodiment = "anatomical"
    MODEL_PATH = MODEL_PATH
