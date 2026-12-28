"""Solve the holding torques and the damping of the anatomical Allosaurus's leg servos.

The statue rests with every joint at its home angle because each servo aims past that angle by the torque it has to
hold divided by its stiffness. This script finds those torques for the masses, the stance and the feet of the built
model, and the damping that is critical at each joint.

1. With every joint at home and nothing moving, only the height and the pitch of the pelvis are open: the soft contacts
   give way until they carry the weight and leave no moment. Inverse dynamics gives the forces at any height and pitch,
   and Newton's method finds the two at which none is left at the pelvis. The forces at the leg joints are then the
   holding torques. Neither foot pushes sideways.
2. The damping of a servo is 2 sqrt(kp I), rounded to three figures. I is the joint's own entry in the mass matrix at
   home, with the root free and the armature included.

The Velociraptor's script finds its torques by letting the statue settle and aiming again. Here that does not converge:
the servos are only a little stiffer than gravity, so a small error in a torque moves the statue far, and each round
overshoots by more than the last.

Run it after any change of a mass, a length, the stance, a foot or a gain:

    python -m environments.allosaurus_fragilis.scripts.solve_preloads            # compare file and solution
    python -m environments.allosaurus_fragilis.scripts.solve_preloads --write    # write the solution, build the model
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple, Sequence

import mujoco
import numpy as np

from .build_anatomy import ASSETS, LEG_HOLD, LEG_JOINTS, LEG_KV, MODEL_NAME

MODEL = ASSETS / MODEL_NAME
GENERATOR = Path(__file__).with_name("build_anatomy.py")


class Solution(NamedTuple):
    hold: tuple[float, ...]  # N.m, the joints of the left leg in the order of LEG_JOINTS
    kv: tuple[int, ...]  # N.m.s/rad, in the same order
    root_z: float  # meters
    root_pitch_deg: float  # negative with the snout up


def solve(model: mujoco.MjModel) -> Solution:
    """The holding torques and the damping for ``model``, whatever its own servos aim at."""
    data = mujoco.MjData(model)
    home = model.key("home").qpos
    dofs = [int(model.joint(f"l_{joint}").dofadr[0]) for joint in LEG_JOINTS]

    def forces(height: float, pitch: float) -> np.ndarray:
        """What has to act on every degree of freedom to keep the animal still at home."""
        data.qpos[:] = home
        data.qpos[2:7] = height, np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0
        mujoco.mj_inverse(model, data)
        return np.array(data.qfrc_inverse)

    at, step = np.array([home[2], 0.0]), 1e-7
    for _ in range(20):
        left_over = forces(*at)[[2, 4]]
        if np.abs(left_over).max() < 1e-6:
            break
        slopes = [(forces(*(at + step * unit))[[2, 4]] - left_over) / step for unit in np.eye(2)]
        at -= np.linalg.solve(np.column_stack(slopes), left_over)
    else:
        raise ValueError(f"No rest found: {left_over} N and N.m are left at the pelvis.")
    hold = forces(*at)[dofs]

    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    mujoco.mj_fullM(model, data, mass)
    kp = np.array([model.actuator(f"l_{joint}").gainprm[0] for joint in LEG_JOINTS])
    kv = 2 * np.sqrt(kp * mass[dofs, dofs])
    return Solution(
        tuple(round(float(torque), 2) for torque in hold),
        tuple(int(float(f"{value:.3g}")) for value in kv),
        float(at[0]),
        float(np.degrees(at[1])),
    )


def write_solution(source: str, hold: Sequence[float], kv: Sequence[int]) -> str:
    """The generator's text with these torques and this damping in it. Nothing else changes."""
    for name, values in (("LEG_HOLD", hold), ("LEG_KV", kv)):
        row = f"{name} = ({', '.join(map(str, values))})"
        source, count = re.subn(rf"^{name} = \(.*\)$", row, source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected one row {name} in the generator, found {count}.")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the solution to build_anatomy.py and run it")
    args = parser.parse_args()
    found = solve(mujoco.MjModel.from_xml_path(str(MODEL)))
    print(f"the pelvis rests {found.root_z:.5f} m high and {-found.root_pitch_deg:.3f} deg nose up")
    print("joint: holding torque in N.m, damping in N.m.s/rad, file -> solution")
    for joint, old, new, old_kv, new_kv in zip(LEG_JOINTS, LEG_HOLD, found.hold, LEG_KV, found.kv, strict=True):
        print(f"  {joint:10s} {old:9.2f} -> {new:9.2f} {old_kv:6d} -> {new_kv:6d}")
    if args.write:
        GENERATOR.write_text(write_solution(GENERATOR.read_text(encoding="utf-8"), *found[:2]), encoding="utf-8")
        subprocess.run([sys.executable, str(GENERATOR)], check=True)
        print(f"wrote {GENERATOR} and built {MODEL}")


if __name__ == "__main__":
    main()
