"""Learn bounded torque corrections to the four-beat Stegosaurus walk."""

import gymnasium as gym
import mujoco
import numpy as np

from . import MODEL_ID, MODEL_PATH
from .axial import ROOT_HEIGHT
from .walk import PERIOD, START, WalkController

DECISION_S = 0.05
MAX_STEPS = round((START + 4 * PERIOD) / DECISION_S)
RESIDUAL_FRACTION = 0.05


class StegosaurusStenopsAnatomicalEnv(gym.Env):
    """Track the controller's nominal path on level ground. Zero action replays the script."""

    metadata: dict[str, list[str]] = {"render_modes": []}
    MODEL_PATH = MODEL_PATH
    embodiment = MODEL_ID.embodiment
    behavior = "locomote"

    def __init__(self, *, behavior: str = "locomote") -> None:
        if behavior != self.behavior:
            raise ValueError("Stegosaurus supports locomote")
        self.model = mujoco.MjModel.from_xml_path(str(self.MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self._substeps = round(DECISION_S / self.model.opt.timestep)
        self._low, self._high = self.model.actuator_ctrlrange.T
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.model.nu,), dtype=np.float32)
        # Replace world position by torso tracking error. Include stride phase and episode progress.
        size = self.model.nq + self.model.nv + 3
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)
        self._active = False

    def _observe(self) -> tuple[np.ndarray, dict]:
        data = self.data
        phase = 2 * np.pi * max(0.0, data.time - START) / PERIOD
        target = self._controller._trajectory(data.time)[1]
        error = data.qpos[:3] - target
        clock = [np.sin(phase), np.cos(phase), self._steps / MAX_STEPS]
        obs = np.concatenate((error, data.qpos[3:], data.qvel, clock)).astype(np.float32)
        info = {
            "forward_m": float(data.qpos[0]),
            "lateral_m": float(data.qpos[1]),
            "height_m": float(data.qpos[2]),
            "tracking_error_m": float(np.linalg.norm(error)),
        }
        return obs, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Stegosaurus uses the reference starting pose")
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._controller = WalkController(self.model)
        self._steps = 0
        self._active = True
        return self._observe()

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before starting a walk")
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.all(np.abs(action) <= 1):
            raise ValueError(f"Expected {self.model.nu} finite torque corrections in [-1, 1]")
        residual = RESIDUAL_FRACTION * self._high * action
        data = self.data
        for _ in range(self._substeps):
            self._controller.step(data)
            np.clip(data.ctrl + residual, self._low, self._high, out=data.ctrl)
            mujoco.mj_step(self.model, data)
        self._steps += 1
        obs, info = self._observe()
        if data.warning.number.any() or not np.isfinite(obs).all():
            self._active = False
            raise RuntimeError("Unstable walking simulation")

        # qpos is current after mj_step, unlike the cached body transforms.
        upright = 1.0 - 2.0 * np.sum(data.qpos[4:6] ** 2)
        terminated = bool(upright < np.cos(np.pi / 4) or info["height_m"] < ROOT_HEIGHT / 2)
        truncated = self._steps >= MAX_STEPS and not terminated
        self._active = not (terminated or truncated)
        cost = (info["tracking_error_m"] / 0.1) ** 2 + 10 * (1 - upright) + 0.1 * np.mean(action**2)
        return obs, 0.0 if terminated else float(np.exp(-cost)), terminated, truncated, info
