"""Compare a four-second glide to neutral wing targets and a fall without air."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from environments.shared.motion.aerodynamics import Air

from .glide import DURATION_S, INCIDENCE_RAD, MODEL_PATH, SPEED_M_S, WINGS, start

FrameCallback = Callable[[mujoco.MjModel, mujoco.MjData], None]


def measure(air: Air, incidence: float, on_frame: FrameCallback | None = None) -> dict:
    """Measure the whole animal's centre of mass. Record every 250 ms, render at 20 Hz."""
    model = air.model
    data = mujoco.MjData(model)
    start(model, data, incidence=incidence)
    center = data.body("torso").subtree_com
    origin = center.copy()
    stride = round(0.05 / model.opt.timestep)
    if stride < 1 or not np.isclose(stride * model.opt.timestep, 0.05):
        raise ValueError("The timestep must divide 50 ms")
    samples = []
    max_drift = 0.0
    steps = round(DURATION_S / model.opt.timestep)
    for tick in range(steps + 1):
        if tick % stride == 0:
            mujoco.mj_forward(model, data)
            max_drift = max(max_drift, abs(float(center[1] - origin[1])))
            if tick % (5 * stride) == 0:
                samples.append(
                    {
                        "time_s": round(data.time, 6),
                        "forward_m": round(float(center[0] - origin[0]), 6),
                        "altitude_m": round(float(center[2]), 6),
                    }
                )
            if on_frame:
                on_frame(model, data)
        if tick < steps:
            air.step(data)
    if data.warning.number.any() or not np.isclose(data.time, DURATION_S) or not np.isfinite(data.qvel).all():
        raise RuntimeError("Invalid or unstable flight trial")
    return {
        "density_kg_m3": air.density,
        "incidence_rad": incidence,
        "forward_m": samples[-1]["forward_m"],
        "drop_m": round(float(origin[2] - center[2]), 6),
        "max_lateral_m": round(max_drift, 6),
        "samples": samples,
    }


def run_trial(model: mujoco.MjModel) -> dict:
    air = Air(model, WINGS)
    glide = measure(air, INCIDENCE_RAD)
    neutral = measure(air, 0.0)
    vacuum = measure(Air(model, WINGS, density=0), INCIDENCE_RAD)
    ballistic_drop = 0.5 * abs(model.opt.gravity[2]) * DURATION_S**2
    checks = {
        "forward_above_90_m": glide["forward_m"] > 90,
        "descends_less_than_10_m": 0 < glide["drop_m"] < 10,
        "saves_5_m_over_neutral": neutral["drop_m"] - glide["drop_m"] > 5,
        "straight_within_1_cm": all(trial["max_lateral_m"] < 0.01 for trial in (glide, neutral, vacuum)),
        "vacuum_matches_free_fall": bool(
            abs(vacuum["drop_m"] - ballistic_drop) < 0.05 and abs(vacuum["forward_m"] - SPEED_M_S * DURATION_S) < 0.01
        ),
    }
    return {
        "mujoco_version": mujoco.__version__,
        "simulation_seconds": DURATION_S,
        "timestep_seconds": model.opt.timestep,
        "initial_speed_m_s": SPEED_M_S,
        "glide": glide,
        "neutral": neutral,
        "vacuum": vacuum,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="also write the measurement report")
    args = parser.parse_args()
    report = run_trial(mujoco.MjModel.from_xml_path(str(MODEL_PATH)))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    print(output, end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
