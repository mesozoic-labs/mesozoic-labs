"""Guard the published proportions, artifact and measured motion of the free-root example."""

import mujoco
import numpy as np

from examples.stegosaurus_stenops.axial import ROOT_HEIGHT
from examples.stegosaurus_stenops.build import MODEL_PATH, write_model
from examples.stegosaurus_stenops.validate import FEET, FloorProbe, run_validation, touchdowns
from examples.stegosaurus_stenops.walk import WalkController


def test_published_model_matches_builder(tmp_path):
    write_model(tmp_path)
    for name in ("model.xml", "limb_skins.xml"):
        assert (tmp_path / name).read_bytes() == MODEL_PATH.with_name(name).read_bytes()


def test_specimen_geometry_and_distinct_footprints():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    probe = FloorProbe(model)
    length = data.site("snout").xpos[0] - data.site("tail_tip").xpos[0]
    assert 5.5 < length < 6.0
    plate_positions = [data.geom(f"plate_{i:02}").xpos for i in range(1, 20)]
    np.testing.assert_array_less(np.diff([p[0] for p in plate_positions]), 0)
    sides = np.sign([p[1] for p in plate_positions])
    np.testing.assert_array_equal(sides[:-1], -sides[1:])
    names = [model.geom(i).name for i in range(model.ngeom)]
    assert sum(name.startswith("plate_") for name in names) == 19
    assert sum(name.startswith("caudal_spike_") for name in names) == 4

    soles = {}
    for leg, geom_ids in zip(FEET, probe.soles, strict=True):
        fore = leg.endswith("f")
        proximal = np.linalg.norm(data.body(f"{leg}_upper").xpos - data.body(f"{leg}_lower").xpos)
        distal = np.linalg.norm(data.body(f"{leg}_lower").xpos - data.body(f"{leg}_foot").xpos)
        # Distances between the joint centers on the scan of the skeleton. The first version of this body used the whole
        # length of the bones instead: 0.450 and 0.312 in the foreleg, 0.868 and 0.498 in the hind leg.
        np.testing.assert_allclose((proximal, distal), (0.355, 0.3845) if fore else (0.767, 0.520), atol=0.001)
        # Exact plan-view bounding rectangle of the oriented sole ellipsoids in the neutral pose.
        assert np.all(model.geom_type[geom_ids] == mujoco.mjtGeom.mjGEOM_ELLIPSOID)
        axis = data.geom_xmat[geom_ids].reshape(-1, 3, 3)[:, :2, :]
        radius = np.linalg.norm(axis * model.geom_size[geom_ids, None, :], axis=-1)
        centers = data.geom_xpos[geom_ids, :2]
        soles[leg] = (centers + radius).max(axis=0) - (centers - radius).min(axis=0)
        # Length and width of the soles, an estimate from the bones of the feet with flesh and horn round them.
        np.testing.assert_allclose(soles[leg], (0.195, 0.290) if fore else (0.330, 0.297), atol=0.001)
    for side in ("l", "r"):
        fore, hind = soles[side + "f"], soles[side + "h"]
        # The fore foot is broader than long and much shorter than the hind foot.
        assert fore[1] > fore[0] and hind[0] > hind[1]
        assert 0.50 < fore[0] / hind[0] < 0.65
        # The first version of this body had 0.37, with soles of 0.161 by 0.252 in front and 0.393 by 0.278 behind.
        assert 0.50 < np.prod(fore) / np.prod(hind) < 0.65


def test_reloading_a_planted_foot_does_not_count_a_second_step():
    load = [0.0, 0.02, 0.009, 0.012, 0.0, 0.0, 0.013]
    clearance = [0.04, -0.001, -0.001, 0.0, 0.003, 0.05, -0.001]
    np.testing.assert_array_equal(touchdowns(load, clearance), [1, 6])


def test_stegosaurus_can_stand_and_repeat_a_four_beat_walk():
    result = run_validation(walk_seconds=14)
    assert result["passed"], [label for label, ok in result["checks"].items() if not ok]
    # The checks ask for two feet on the ground. Three carry the animal at every moment of the steady walk.
    assert result["walk"]["min_loaded_feet"] >= 3


def test_the_animal_stays_on_its_feet_when_the_walk_stops_in_the_middle_of_a_step():
    """The trunk has to rise slowly after a stop. When it rose at once, the animal fell over after this one."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    controller = WalkController(model)
    low, high = np.moveaxis(model.jnt_range[model.dof_jntid[controller.vidx]], -1, 0)
    upright, spare = [], []
    while data.time < 12.13:
        controller.step(data, walking=data.time < 8.13)
        mujoco.mj_step(model, data)
        angles = data.qpos[controller.qidx]
        upright.append(data.body("torso").xmat[8])
        spare.append(np.minimum(angles - low, high - angles).min())
    assert np.degrees(np.arccos(min(upright))) < 4
    assert min(spare) > 0, "a joint of a leg runs past its stop"
    np.testing.assert_allclose(data.qpos[2], ROOT_HEIGHT, atol=0.005)
