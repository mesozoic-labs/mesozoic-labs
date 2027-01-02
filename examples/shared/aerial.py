"""Command-conditioned, short glides in still air. No launch, thrust or altitude hold."""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, cos, degrees, exp, hypot, pi, radians, sin
from pathlib import Path
from typing import Protocol

import gymnasium as gym
import mujoco
import numpy as np

from examples.quetzalcoatlus_northropi import glide
from examples.quetzalcoatlus_northropi.env import DECISION_S, MAX_BANK_DEG, GlidePlant

BEHAVIORS = ("hold", "recover", "locomote", "follow_direction")


class FlightPlant(Protocol):
    """One free torso with two independent, normalized incidence commands."""

    model: mujoco.MjModel
    data: mujoco.MjData

    def start(self, bank: float) -> None: ...
    def advance(self, action) -> np.ndarray: ...


@dataclass(frozen=True)
class Glider:
    """Species-specific plant and command range around its measured reference glide."""

    plant: Callable[[], FlightPlant]
    model_path: Path
    speed: float
    sink: float
    speed_range: float
    turn_deg: float
    pulse_nm: float
    max_bank_deg: float
    decision_s: float
    duration: float
    min_speed: float


_GLIDERS = {
    "quetzalcoatlus_northropi": Glider(
        GlidePlant,
        glide.MODEL_PATH,
        speed=glide.SPEED_M_S,
        sink=1.7,
        speed_range=0.5,
        turn_deg=2.0,
        pulse_nm=250.0,
        max_bank_deg=MAX_BANK_DEG,
        decision_s=DECISION_S,
        duration=glide.DURATION_S,
        min_speed=15.0,
    )
}
SPECIES = tuple(_GLIDERS)


@dataclass(frozen=True)
class Task:
    species: str
    behavior: str

    def __post_init__(self) -> None:
        if self.species not in SPECIES:
            raise ValueError(f"Unknown aerial species: {self.species}")
        if self.behavior not in BEHAVIORS:
            raise ValueError(f"Unknown aerial behavior: {self.behavior}")

    @property
    def parent(self) -> str | None:
        index = BEHAVIORS.index(self.behavior)
        return BEHAVIORS[index - 1] if index else None

    @property
    def glider(self) -> Glider:
        return _GLIDERS[self.species]

    @property
    def model_path(self) -> Path:
        return self.glider.model_path


@dataclass(frozen=True)
class Command:
    bank_deg: float
    pulse_nm: float
    speed_m_s: float
    course_deg: float


def _command(task: Task, rng: np.random.Generator, options: dict) -> Command:
    """Sample training starts or pin a reproducible test condition."""
    glider = task.glider
    recovering = task.behavior == "recover"
    cruise = task.behavior in ("locomote", "follow_direction")
    steering = task.behavior == "follow_direction"
    bank = glider.max_bank_deg if recovering else 1.0
    speed = glider.speed_range if cruise else 0.0
    turn = glider.turn_deg if steering else 0.0
    limits = {
        "bank_deg": (-bank, bank),
        "pulse_nm": (-glider.pulse_nm, glider.pulse_nm) if recovering else (0.0, 0.0),
        "speed_m_s": (glider.speed - speed, glider.speed + speed),
        "course_deg": (-turn, turn),
    }
    unknown = options.keys() - limits.keys()
    if unknown:
        raise ValueError(f"Unknown aerial options: {unknown}")
    if options:
        # A specified scenario has no additional hidden random disturbances.
        values = dict(bank_deg=0.0, pulse_nm=0.0, speed_m_s=glider.speed, course_deg=0.0)
        values.update({key: float(value) for key, value in options.items()})
        for key, (low, high) in limits.items():
            if not low <= values[key] <= high:
                raise ValueError(f"{key} must be in [{low}, {high}] for {task.behavior}")
        return Command(**values)
    if recovering:
        sign = float(rng.choice([-1.0, 1.0]))
        if rng.random() < 0.5:
            return Command(0.0, sign * glider.pulse_nm, glider.speed, 0.0)
        return Command(sign * rng.uniform(bank / 2, bank), 0.0, glider.speed, 0.0)
    return Command(rng.uniform(-bank, bank), 0.0, glider.speed + rng.uniform(-speed, speed), rng.uniform(-turn, turn))


class AerialEnv(gym.Env):
    """One policy interface across trim, roll recovery, cruise and course tracking.

    The two actions change wing incidence. All tasks append the signed errors
    in airspeed, sink and course to the same joint and free-body state.
    """

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(self, task: Task):
        self.task = task
        self.plant = task.glider.plant()
        self.model, self.data = self.plant.model, self.plant.data
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        size = self.model.nq - 3 + self.model.nv + 3
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)
        self._active = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._active = False
        self.command = _command(self.task, self.np_random, options or {})
        self.plant.start(self.command.bank_deg)
        self._origin = self.data.body("torso").subtree_com.copy()
        self._steps = 0
        self._active = True
        return self._observe()

    def _observe(self) -> tuple[np.ndarray, dict]:
        mujoco.mj_subtreeVel(self.model, self.data)
        body = self.data.body("torso")
        # Airspeed and ground speed coincide in this still-air trial. Measure
        # translation at the whole-animal COM, not at a point on the torso.
        vx, vy, vz = body.subtree_linvel
        speed = hypot(vx, vy, vz)
        rotation = body.xmat.reshape(3, 3)
        u, v, w = rotation.T @ body.subtree_linvel
        heading = atan2(rotation[1, 0], rotation[0, 0])
        course = atan2(vy, vx)
        target = radians(self.command.course_deg)
        course_error = atan2(sin(course - target), cos(course - target))
        speed_error = speed - self.command.speed_m_s
        sink_error = -vz - self.task.glider.sink
        obs = np.concatenate((self.data.qpos[3:], self.data.qvel, [speed_error, sink_error, course_error])).astype(
            np.float32
        )
        if self.data.warning.number.any() or not np.isfinite(obs).all() or not np.isfinite(body.subtree_com).all():
            self._active = False
            raise RuntimeError("Unstable aerial simulation")
        dx, dy, dz = body.subtree_com - self._origin
        # Height equivalent of lost gravitational + translational kinetic energy.
        # Slowing down to reduce descent must not buy free range.
        kinetic_loss = (self.task.glider.speed**2 - speed**2) / (2 * abs(self.model.opt.gravity[2]))
        info = {
            "time_s": self._steps * self.task.glider.decision_s,
            "speed_command_m_s": self.command.speed_m_s,
            "course_command_deg": self.command.course_deg,
            "airspeed_m_s": speed,
            "speed_error_m_s": speed_error,
            "sink_m_s": float(-vz),
            "course_deg": degrees(course),
            "course_error_deg": degrees(course_error),
            "heading_deg": degrees(heading),
            "sideslip_deg": degrees(atan2(v, hypot(u, w))),
            "bank_deg": degrees(atan2(rotation[2, 1], rotation[2, 2])),
            "along_m": float(dx * cos(target) + dy * sin(target)),
            "across_m": float(dy * cos(target) - dx * sin(target)),
            "drop_m": float(-dz),
            "energy_loss_m": float(kinetic_loss - dz),
        }
        return obs, info

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before starting an aerial trial")
        # The audit applies a 100 ms torque about world X after one second.
        applied = self.data.body("torso").xfrc_applied
        glider = self.task.glider
        pulse = self.command.pulse_nm if 1.0 <= self._steps * glider.decision_s < 1.1 else 0.0
        previous = applied[3]
        try:
            applied[3] += pulse
            action = self.plant.advance(action)
        finally:
            applied[3] = previous
        self._steps += 1
        obs, info = self._observe()
        info["pulse_nm"] = pulse
        body = self.data.body("torso")
        direction = radians(self.command.course_deg)
        vx, vy = body.subtree_linvel[:2]
        progress = vx * cos(direction) + vy * sin(direction)
        failure = None
        if body.subtree_com[2] <= 0:
            failure = "ground"
        elif body.xmat[8] < cos(pi / 4):
            failure = "tilt"
        elif progress < glider.min_speed:
            failure = "low_progress"
        info["failure"] = failure
        terminated = failure is not None
        truncated = self._steps >= round(glider.duration / glider.decision_s)
        self._active = not (terminated or truncated)
        # Separate course and sideslip. A glider sliding sideways can point
        # at the target, and a level torso can drift off the requested path.
        cost = (
            (info["speed_error_m_s"] / 0.75) ** 2
            + ((info["sink_m_s"] - self.task.glider.sink) / 1.5) ** 2
            + (info["course_error_deg"] / 2.0) ** 2
            + (info["sideslip_deg"] / 8.0) ** 2
            + 10.0 * (1.0 - body.xmat[8])
            + 0.05 * (action @ action)
        )
        if self.task.behavior in ("locomote", "follow_direction"):
            # Charge losses per metre of progress. No bonus for energy gained
            # from the initial conditions or actuator work.
            cost += 3.0 * max(0.0, info["energy_loss_m"]) / max(1.0, info["along_m"])
        reward = 0.0 if terminated else exp(-cost)
        return obs, reward, terminated, truncated, info
