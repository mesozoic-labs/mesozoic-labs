"""Check panel forces and their application to a free body in MuJoCo."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from environments.shared.motion.aerodynamics import Air, Wing

PANEL = Wing("panel", area_m2=2, lift_slope=5, lift_limit=1.2, profile_drag=0.02, induced_drag=0.04)


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option gravity="0 0 0"/>
          <worldbody>
            <body>
              <freejoint/>
              <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
              <site name="panel" pos="0 2 0"/>
            </body>
          </worldbody>
        </mujoco>
    """)


def test_lift_is_normal_to_motion_and_drag_dissipates_energy():
    ideal = replace(PANEL, profile_drag=0, induced_drag=0)
    for vertical in (-1, 1):
        velocity = np.array([10, 0, vertical])
        lift = ideal.force(velocity, 1)
        assert lift[2] * vertical < 0
        assert lift @ velocity == pytest.approx(0)
        force = PANEL.force(velocity, 1)
        assert force @ velocity < 0
        np.testing.assert_allclose(PANEL.force(2 * velocity, 1), 4 * force)
        np.testing.assert_allclose(PANEL.force(velocity, 2), 2 * force)
    # At broadside the high-incidence continuation is pure pressure and profile drag.
    broadside = PANEL.force(np.array([0, 0, 10]), 1)
    assert broadside[2] < -2
    np.testing.assert_array_equal(broadside[:2], [0, 0])


@pytest.mark.parametrize(("density", "wind"), [(0, [0, 0, 0]), (1, [10, 2, -1])])
def test_no_load_in_vacuum_or_when_moving_with_the_air(model, density, wind):
    model.opt.wind[:] = wind
    data = mujoco.MjData(model)
    data.qvel[:3] = [10, 2, -1]
    Air(model, (PANEL,), density=density).step(data)
    np.testing.assert_array_equal(data.qacc, np.zeros(6))


def test_wind_and_rotation_at_an_offset_site_preserve_external_loads(model):
    data = mujoco.MjData(model)
    data.qpos[3:] = np.array([1, 0, 0, 1]) / np.sqrt(2)  # Forward is world +Y.
    data.qvel[1] = 15
    data.qvel[5] = 1
    model.opt.wind[1] = 3
    external = np.array([1, 3, 5, 4, 2, -1])
    data.qfrc_applied[:] = external
    air = Air(model, (PANEL,), density=1)
    air.step(data)
    np.testing.assert_allclose(air.generalized_force, [0, -2, 0, 0, 0, 4], atol=1e-12)
    # The site is 2 m left of the centre. Yaw takes 2 m/s off the 12 m/s
    # through-air speed, giving 2 N of profile drag and +4 N m of yaw torque.
    np.testing.assert_allclose(data.qacc, external + [0, -2, 0, 0, 0, 4])
    np.testing.assert_array_equal(data.qfrc_applied, external)


def test_invalid_panel_and_air_parameters(model):
    for changes in ({"area_m2": 0}, {"lift_slope": np.nan}, {"profile_drag": -0.01}):
        with pytest.raises(ValueError, match="area"):
            replace(PANEL, **changes)
    for density in (-1, np.inf):
        with pytest.raises(ValueError, match="density"):
            Air(model, (PANEL,), density=density)
    model.opt.viscosity = 1e-5
    with pytest.raises(ValueError, match="native"):
        Air(model, (PANEL,))
    model.opt.viscosity = 0
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    with pytest.raises(ValueError, match="RK4"):
        Air(model, (PANEL,))
