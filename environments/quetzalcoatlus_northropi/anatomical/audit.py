"""Measure the physical assumptions and closed-loop control of the four-second flight reference."""

import argparse
import json
from collections.abc import Callable
from dataclasses import replace
from math import atan2, degrees
from pathlib import Path

import mujoco
import numpy as np

from environments.shared.motion.aerodynamics import Air, Wing

from .env import DECISION_S, GlideEnv
from .glide import DURATION_S, INCIDENCE_RAD, MODEL_PATH, WINGS, motion, start
from .validate import measure

Policy = Callable[[np.ndarray], np.ndarray]
BANKS = (-5.0, -2.5, 0.0, 2.5, 5.0)


def bank_angle(observation: np.ndarray) -> float:
    """Roll in radians from the torso quaternion, positive when the left wing rises."""
    w, x, y, z = map(float, observation[:4])
    return atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def level_wings(observation: np.ndarray) -> np.ndarray:
    """A differential pitch controller using only the same 18 values available to a policy."""
    roll_rate = float(observation[11])  # Root angular velocity about local +X.
    lateral_speed = float(observation[9])  # Root linear velocity along world +Y.
    signal = 8 * bank_angle(observation) + 1.5 * roll_rate - 2 * lateral_speed
    correction = max(-1.0, min(signal, 1.0))
    return np.array([-correction, correction], dtype=np.float32)


def episode(env: GlideEnv, policy: Policy, bank_deg: float, *, disturbance: bool = False) -> dict:
    """Challenge the controller from a bank or with an external roll torque at one second."""
    obs, info = env.reset(seed=0, options={"bank_deg": bank_deg})
    origin = info["altitude_m"]
    error = []
    score = max_drift = max_action = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        if disturbance:
            # World X, about the torso centre. The pulse spans two 50 ms decisions.
            tick = round(env.data.time / DECISION_S)
            env.data.body("torso").xfrc_applied[3] = 250.0 if 20 <= tick < 22 else 0.0
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        error.append(degrees(bank_angle(obs)))
        score += reward
        max_drift = max(max_drift, abs(info["lateral_m"]))
        max_action = max(max_action, float(np.abs(action).max()))
    forward = env.data.body("torso").xmat.reshape(3, 3)[:, 0]
    return {
        "end_heading_deg": round(degrees(atan2(forward[1], forward[0])), 4),
        "completed": not terminated,
        "time_s": round(env.data.time, 3),
        "forward_m": round(info["forward_m"], 4),
        "drop_m": round(origin - info["altitude_m"], 4),
        "last_second_peak_bank_deg": round(max(map(abs, error[-round(1 / DECISION_S) :])), 4),
        "max_lateral_m": round(max_drift, 4),
        "end_speed_m_s": round(float(np.linalg.norm(env.data.body("torso").subtree_linvel)), 4),
        "peak_action": round(max_action, 4),
        "return": round(score, 4),
    }


def compare_controls(env: GlideEnv, policy: Policy) -> list[dict]:
    """The same starts for a scripted controller, fixed targets or a learned policy."""
    return [dict(bank_deg=bank, **episode(env, policy, bank)) for bank in BANKS]


def strip_model(count: int) -> tuple[mujoco.MjModel, tuple[Wing, ...]]:
    """Divide each trapezoid into equal span intervals with their own speed and pressure centre."""
    if count < 1:
        raise ValueError("At least one strip per wing")
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    chord = np.linspace(1.40, 0.10, count + 1)
    width = 4.8 / count
    wings = []
    for side, sign, wing in zip(("l", "r"), (1, -1), WINGS, strict=True):
        body = spec.body(f"{side}_wing")
        for i, (root, tip) in enumerate(zip(chord[:-1], chord[1:], strict=True)):
            y = width * (i + (root + 2 * tip) / (3 * (root + tip)))
            name = f"{side}_strip_{i}"
            body.add_site(name=name, pos=[0, sign * y, 0], rgba=[0, 0, 0, 0])
            wings.append(replace(wing, site=name, area_m2=float(width * (root + tip) / 2)))
    return spec.compile(), tuple(wings)


def sensitivity() -> list[dict]:
    """One change per run. Area cases change only the force multiplier, not the geometry."""

    def trial(model, wings, **setting):
        run = measure(Air(model, wings), INCIDENCE_RAD)
        return {**setting, "forward_m": run["forward_m"], "drop_m": run["drop_m"]}

    base = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    runs = [trial(base, WINGS, mass_kg=mujoco.mj_getTotalmass(base))]
    for mass in (180, 225, 250):
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        mujoco.mj_setTotalmass(model, mass)
        mujoco.mj_setConst(model, mujoco.MjData(model))
        runs.append(trial(model, WINGS, mass_kg=mass))
    for area in (8.02, 9.55, 11.36):
        wings = tuple(replace(wing, area_m2=area / 2) for wing in WINGS)
        runs.append(trial(base, wings, effective_area_m2=area))
    # Move only the torso's inertial centre along X. It carries 80% of the mass.
    for offset in (-0.01, 0.01):
        # Recompile to clear the same-frame shortcut for the original zero offset.
        spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
        spec.body("torso").ipos[0] = offset
        runs.append(trial(spec.compile(), WINGS, torso_com_shift_m=offset))
    for strips in (4, 8):
        model, wings = strip_model(strips)
        runs.append(trial(model, wings, strips_per_wing=strips))
    return runs


def load_history() -> dict:
    """Sample every physics step, including the initial pitch actuator transient."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    air = Air(model, WINGS)
    start(model, data)
    dt = model.opt.timestep
    forces, moments, angles = [], [], []
    for _ in range(round(DURATION_S / dt)):
        air.step(data)
        # The three free translations are world coordinates. Their generalized
        # forces sum both wings' applied loads before gravity or joint actuation.
        forces.append(air.generalized_force[:3])
        moments.append(data.actuator_force.copy())
        angles.append(data.qpos[7:].copy())
    peak = np.max(np.abs(moments), axis=0)
    vertical = np.asarray(forces)[:, 2]
    return {
        "weight_n": round(mujoco.mj_getTotalmass(model) * abs(float(model.opt.gravity[2])), 3),
        "mean_vertical_force_n": round(float(vertical.mean()), 3),
        "peak_vertical_force_n": round(float(vertical.max()), 3),
        "peak_moment_nm": {model.actuator(i).name: round(float(value), 3) for i, value in enumerate(peak)},
        "peak_moment_fraction": round(float(np.max(peak / model.actuator_forcerange[:, 1])), 4),
        "peak_travel_fraction": round(float(np.max(np.abs(angles) / model.jnt_range[1:, 1])), 4),
    }


def audit() -> dict:
    with GlideEnv() as env:

        def fixed(obs):
            return np.zeros(2, dtype=np.float32)

        control = compare_controls(env, fixed)
        active = compare_controls(env, level_wings)
        push = {
            name: episode(env, policy, 0, disturbance=True)
            for name, policy in (("fixed", fixed), ("active", level_wings))
        }
    loads = load_history()
    checks = {
        "level_glide_within_actuator_and_joint_limits": max(
            loads["peak_moment_fraction"], loads["peak_travel_fraction"]
        )
        < 1,
        "all_finish": all(run["completed"] for run in [*control, *active, *push.values()]),
        "active_bank_under_one_degree_in_last_second": all(run["last_second_peak_bank_deg"] < 1 for run in active),
        "active_drift_under_half_metre": all(run["max_lateral_m"] < 0.5 for run in active),
        "active_drop_under_ten_metres": all(0 < run["drop_m"] < 10 for run in active),
        "less_drift_after_pulse": push["active"]["max_lateral_m"] < push["fixed"]["max_lateral_m"],
    }
    return {
        "mujoco_version": mujoco.__version__,
        "fixed": control,
        "active": active,
        "pulse": push,
        "loads": loads,
        "sensitivity": sensitivity(),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="save the level reference motion at 24 frames per second")
    parser.add_argument("--json", type=Path, help="write the audit report")
    args = parser.parse_args()
    result = audit()
    if args.trace:
        times, poses = motion(mujoco.MjModel.from_xml_path(str(MODEL_PATH)))
        np.savez_compressed(args.trace, time=times, qpos=poses)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(report, encoding="utf-8")
    print(report, end="")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
