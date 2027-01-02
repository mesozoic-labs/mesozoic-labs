"""Repeatable flight probes. Completing a trial alone says nothing about control quality."""

from collections.abc import Callable
from statistics import fmean

import numpy as np

from .aerial import AerialEnv, Task


def scenarios(task: Task) -> dict[str, dict[str, float]]:
    """Use mirrored starts or commands and no random variation during evaluation."""
    glider = task.glider
    if task.behavior == "hold":
        return {"level": {"bank_deg": 0}, "left_up": {"bank_deg": 1}, "right_up": {"bank_deg": -1}}
    if task.behavior == "recover":
        return {
            "left_up": {"bank_deg": glider.max_bank_deg},
            "right_up": {"bank_deg": -glider.max_bank_deg},
            "left_half": {"bank_deg": glider.max_bank_deg / 2},
            "right_half": {"bank_deg": -glider.max_bank_deg / 2},
            "positive_pulse": {"pulse_nm": glider.pulse_nm},
            "negative_pulse": {"pulse_nm": -glider.pulse_nm},
        }
    speeds = {
        "slow": glider.speed - glider.speed_range,
        "reference": glider.speed,
        "fast": glider.speed + glider.speed_range,
    }
    if task.behavior == "locomote":
        return {key: {"speed_m_s": speed} for key, speed in speeds.items()}
    return {
        f"{key}_{turn}": {"speed_m_s": speed, "course_deg": angle}
        for key, speed in speeds.items()
        for turn, angle in [("left", glider.turn_deg), ("right", -glider.turn_deg)]
    }


def _episode(env: AerialEnv, predict: Callable[[np.ndarray], np.ndarray], name: str, options: dict) -> dict:
    obs, _ = env.reset(seed=0, options=options)
    rows = []
    score = 0.0
    settled_since = None
    # For cruise tasks, keep the acceptance bands for adjacent commands disjoint.
    speed_tolerance = (
        0.4 * env.task.glider.speed_range if env.task.behavior in ("locomote", "follow_direction") else 0.5
    )
    while True:
        obs, reward, terminated, truncated, row = env.step(predict(obs))
        rows.append(row)
        score += reward
        # A roll pulse interrupts any previous steady interval. Count only
        # continuous tracking up to the end, never a brief crossing.
        tracking = (
            not row["pulse_nm"]
            and abs(row["bank_deg"]) <= 1.0
            and abs(row["course_error_deg"]) <= 0.75
            and abs(row["sideslip_deg"]) <= 5.0
            and abs(row["speed_error_m_s"]) <= speed_tolerance
            and abs(row["sink_m_s"] - env.task.glider.sink) <= 0.75
        )
        if not tracking:
            settled_since = None
        elif settled_since is None:
            settled_since = row["time_s"]
        if terminated or truncated:
            break
    if terminated or settled_since is None or row["time_s"] - settled_since < 0.5:
        settled_since = None
    return {
        "name": name,
        "start_bank_deg": env.command.bank_deg,
        "pulse_nm": env.command.pulse_nm,
        "speed_command_m_s": env.command.speed_m_s,
        "course_command_deg": env.command.course_deg,
        "completed": not terminated,
        "failure": row["failure"],
        "time_s": row["time_s"],
        "return": score,
        "settled_since_s": settled_since,
        "along_m": row["along_m"],
        "max_cross_track_m": max(abs(step["across_m"]) for step in rows),
        "drop_m": row["drop_m"],
        "energy_loss_m": row["energy_loss_m"],
        "end_speed_m_s": row["airspeed_m_s"],
        "end_course_deg": row["course_deg"],
        "end_heading_deg": row["heading_deg"],
        "peak_sideslip_deg": max(abs(step["sideslip_deg"]) for step in rows),
        "last_second_peak_bank_deg": max(
            abs(step["bank_deg"]) for step in rows[-round(1 / env.task.glider.decision_s) :]
        ),
        "mean_speed_error_m_s": fmean(abs(step["speed_error_m_s"]) for step in rows),
        "mean_course_error_deg": fmean(abs(step["course_error_deg"]) for step in rows),
    }


def evaluate(task: Task, predict: Callable[[np.ndarray], np.ndarray]) -> dict:
    """Report all starts, including early failures. Thresholds are diagnostic only."""
    with AerialEnv(task) as env:
        episodes = [_episode(env, predict, name, options) for name, options in scenarios(task).items()]
    return {
        "behavior": task.behavior,
        "episodes": episodes,
        "summary": {
            "trials": len(episodes),
            "completed": sum(row["completed"] for row in episodes),
            "settled": sum(row["settled_since_s"] is not None for row in episodes),
            "mean_return": fmean(row["return"] for row in episodes),
            "mean_drop_m": fmean(row["drop_m"] for row in episodes),
            "mean_energy_loss_m": fmean(row["energy_loss_m"] for row in episodes),
            "mean_speed_error_m_s": fmean(row["mean_speed_error_m_s"] for row in episodes),
            "mean_course_error_deg": fmean(row["mean_course_error_deg"] for row in episodes),
            "worst_sideslip_deg": max(row["peak_sideslip_deg"] for row in episodes),
        },
    }
