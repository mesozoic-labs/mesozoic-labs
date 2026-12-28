"""The holding torques and the damping of the leg servos are the solution for the model's own masses and stance."""

import mujoco
import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts.build_anatomy import LEG_HOLD, LEG_KV
from environments.allosaurus_fragilis.scripts.solve_preloads import GENERATOR, MODEL, solve, write_solution


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL))


def test_the_generator_holds_the_solution_for_its_own_body(model):
    """A new mass, length, stance, foot or gain needs new torques: run scripts/solve_preloads.py --write."""
    found = solve(model)
    assert found.hold == pytest.approx(LEG_HOLD, abs=0.02)
    assert found.kv == LEG_KV


def test_the_statue_rests_with_every_joint_at_home(model):
    """The torques that the first body used, for a level pelvis and a straight push under the middle toe, left 0.17."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    for _ in range(round(8 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    joints = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    assert np.degrees(np.abs(data.qpos[joints]).max()) < 0.1
    # The pelvis finds the height that the script computes. It still rocks by a few hundredths of a degree.
    assert data.qpos[2] == pytest.approx(solve(model).root_z, abs=2e-4)


def test_writing_a_solution_changes_two_rows_and_nothing_else():
    source = GENERATOR.read_text(encoding="utf-8")
    spoiled = write_solution(source, (1.0,) * 5, (1,) * 5)
    changed = [new for old, new in zip(source.splitlines(), spoiled.splitlines(), strict=True) if old != new]
    assert changed == ["LEG_HOLD = (1.0, 1.0, 1.0, 1.0, 1.0)", "LEG_KV = (1, 1, 1, 1, 1)"]
    assert write_solution(spoiled, LEG_HOLD, LEG_KV) == source
