"""The Stegosaurus example keeps the proportions of the skeleton that it shows, NHMUK PV R36730.

Meters, kilograms and degrees. x points forward from the hip joints, y to the left and z up from the ground. Each
proportion has its best value and the lowest and highest one that the evidence allows. The distances between two joints
of a leg are measured on the bones. The standing pose, the flesh and the places that depend on them are estimates. How
high the head and the tail are held and how deep the belly hangs is chosen.

Sources:

- Bones, surface scan of the mounted skeleton, and all places taken from it: Maidment, Brassey and Barrett 2015,
  doi:10.1371/journal.pone.0138352. The left foreleg, the left hip blade and tail vertebrae 4 to 19 of the mount are
  replicas. Each cut through trunk, neck and tail is drawn round these bones.
- Flesh of the tail: Mallison 2011, Palaeontologia Electronica 14 (2) 10A, for the relative Kentrosaurus.
- Head: Lautenschlager et al. 2016, doi:10.1038/srep26495.
- Stops of elbow and knee: Kentrosaurus in Mallison 2010, doi:10.1007/s00015-010-0024-2. The knee stops at 175
  instead of 180 degrees so that it does not lock.
- Weight: Brassey, Maidment and Barrett 2015, doi:10.1098/rsbl.2014.0984.
- Densities, center of mass and load on the hind feet: Dempsey et al. 2025, doi:10.1111/brv.70026.
"""

from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from environments.shared.surface_bounds import edge_crossings, transverse_section
from examples.stegosaurus_stenops.build import MODEL_PATH
from examples.stegosaurus_stenops.validate import FEET, summarize, trial
from examples.stegosaurus_stenops.walk import PERIOD, START, WalkController

#: Best value, lowest, highest, and how close the model comes to the best value.
PROPORTIONS = {
    # The skeleton as it stands.
    "hip joints above the ground": (1.48, 1.45, 1.51, 0.001),
    "shoulder joints above the ground": (0.842, 0.76, 0.90, 0.001),
    "shoulder joints ahead of the hip joints": (1.34, 1.27, 1.42, 0.001),
    "between the hip joints": (0.518, 0.50, 0.54, 0.001),
    "between the shoulder joints": (0.56, 0.46, 0.60, 0.001),
    "hip joint to knee joint": (0.767, 0.75, 0.78, 0.001),
    "knee joint to ankle joint": (0.520, 0.515, 0.537, 0.001),
    "shoulder joint to elbow joint": (0.355, 0.345, 0.365, 0.001),
    "elbow joint to wrist joint": (0.3845, 0.375, 0.395, 0.001),
    "ankle joints above the ground": (0.205, 0.18, 0.21, 0.001),
    "wrist joints above the ground": (0.175, 0.155, 0.18, 0.001),
    "inside angle of the knee": (165, 160, 172, 1),
    "inside angle of the elbow": (135, 110, 145, 1),
    "knee ahead of the hip joint": (0.051, 0, 0.10, 0.01),
    "elbow behind the shoulder joint": (0.207, 0.16, 0.25, 0.01),
    # The legs of the model bend in upright planes. Those of the skeleton stand a little askew.
    "ankles beside the midline": (0.285, 0.21, 0.29, 0.03),
    "wrists beside the midline": (0.27, 0.25, 0.31, 0.02),
    # The outline.
    "beak to tail tip": (5.70, 5.5, 6.0, 0.001),
    "beak ahead of the hip joints": (2.815, 2.70, 2.85, 0.001),
    "beak above the ground": (1.085, 0.6, 1.3, 0.001),
    "tail tip behind the hip joints": (2.885, 2.80, 2.95, 0.001),
    "tail tip above the ground": (1.529, 1.3, 1.9, 0.001),
    "middle of the tail 1.24 m behind the hip joints": (1.613, 1.50, 1.72, 0.01),
    "top of the back": (1.895, 1.86, 1.92, 0.01),
    "lowest place of the belly": (0.696, 0.62, 0.80, 0.01),
    "greatest width, over the front corners of the hip blades": (1.322, 1.28, 1.36, 0.01),
    "greatest width ahead of the hip joints": (0.50, 0.45, 0.55, 0.03),
    "width of the head": (0.184, 0.176, 0.196, 0.005),
    "highest plate above the ground": (2.38, 2.30, 2.45, 0.01),
    # The published weight of this animal is the lowest of the range. The two published bodies have their center of mass
    # 0.381 and 0.428 ahead of the hip joints and 0.134 and 0.178 below them. The flesh of the cuts below gives the values
    # here with the published densities.
    "weight": (1560, 1560, 2120, 0.01),
    "each hind limb": (91, 53, 109, 1),
    "each forelimb": (41, 36, 41, 1),
    "head": (6, 5, 8, 1),
    "center of mass ahead of the hip joints": (0.383, 0.38, 0.43, 0.005),
    "center of mass below the hip joints": (0.234, 0.13, 0.25, 0.005),
}
#: Cuts through tail, trunk and neck at x: lowest and highest point, greatest width, area in square meters.
CUTS = {
    -2.20: (1.441, 1.688, 0.116, 0.0239),
    -1.60: (1.405, 1.796, 0.196, 0.0635),
    -1.00: (1.368, 1.860, 0.318, 0.1196),
    -0.60: (1.288, 1.892, 0.476, 0.2130),
    -0.20: (1.055, 1.895, 1.004, 0.5706),
    0.05: (0.965, 1.852, 1.024, 0.6945),
    0.20: (0.905, 1.828, 0.956, 0.7244),
    0.50: (0.812, 1.799, 1.322, 0.9308),
    0.66: (0.778, 1.777, 1.046, 0.8491),
    0.95: (0.728, 1.706, 0.976, 0.7511),
    1.25: (0.696, 1.570, 0.868, 0.6137),
    1.50: (0.730, 1.392, 0.620, 0.3344),
    1.86: (0.884, 1.200, 0.316, 0.0790),
    2.15: (0.984, 1.262, 0.236, 0.0519),
}
#: Half widths of four of these cuts at shares of their height, from the belly to the back. They show the shelf of the hip
#: blades under a back shaped like a roof, the narrower flank below it, and the upper edge of the shoulder blades.
SHARES = (0.1, 0.25, 0.5, 0.7, 0.8, 0.9)
SHAPES = {
    -0.20: (0.2890, 0.4057, 0.5025, 0.3675, 0.2533, 0.1394),
    0.50: (0.3966, 0.4773, 0.5438, 0.6596, 0.5869, 0.3110),
    1.10: (0.3128, 0.4311, 0.4608, 0.4139, 0.4093, 0.3428),
    1.25: (0.2853, 0.3962, 0.4318, 0.3897, 0.3506, 0.3076),
}
#: Centers (x, z) of the two vertebrae before and behind each joint of neck and tail in the standing pose.
VERTEBRAE = {
    "neck": ((1.506, 1.139), (1.404, 1.198)),  # last of the neck, first of the back
    "tail_1": ((-0.459, 1.579), (-0.521, 1.584)),  # tail vertebrae 5 and 6
    "tail_2": ((-1.107, 1.616), (-1.172, 1.615)),  # 14 and 15
    "tail_3": ((-1.819, 1.590), (-1.880, 1.590)),  # 24 and 25
    "tail_4": ((-2.251, 1.574), (-2.308, 1.570)),  # 32 and 33
}
#: Inside angles at both stops.
STOPS = {"lh": (60, 175), "lf": (60, 170)}
#: Weight of each body from the volumes of the reconstructed animal and the densities of Dempsey et al.
PARTS = {
    "torso": 1013.0,
    "neck": 89.2,
    "tail_1": 110.4,
    "tail_2": 57.6,
    "tail_3": 14.8,
    "tail_4": 9.8,
    "lh_upper": 62.0,
    "lh_lower": 18.7,
    "lh_foot": 10.7,
    "lf_upper": 23.3,
    "lf_lower": 10.5,
    "lf_foot": 7.4,
}
#: Share of the weight on the hind feet at rest: lowest, highest.
HIND_LOAD = (0.61, 0.70)
#: Share of critical damping in the joints of neck and tail, kept from the first version of the body.
DAMPING_SHARE = {
    "neck_pitch": 0.37,
    "neck_yaw": 0.30,
    "tail_1_yaw": 0.18,
    "tail_1_pitch": 0.13,
    "tail_2_yaw": 0.18,
    "tail_3_yaw": 0.27,
    "tail_3_pitch": 0.20,
    "tail_4_yaw": 0.42,
}
#: A row of ellipsoids cannot follow the hide more closely where two of them meet.
HULL_TOLERANCE_M = 0.20
MIRROR = np.array([1, -1, 1])


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """Every joint at zero: the pose of the evidence."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def place(data, body):
    """Joint of a body, forward from the hip joints."""
    return data.body(body).xpos - [data.body("lh_upper").xpos[0], 0, 0]


@pytest.fixture(scope="module")
def hide(model, standing):
    """Corners of the triangles of the drawn trunk, neck and tail, forward from the hip joints."""
    skin = model.skin("axial_hide")
    points = model.skin_vert[skin.vertadr[0] :][: skin.vertnum[0]].astype(float)
    triangles = model.skin_face[skin.faceadr[0] :][: skin.facenum[0]]
    return points[triangles] - [standing.body("lh_upper").xpos[0], 0, 0]


def cut(hide, x):
    """Lowest and highest point, greatest width and area of a cut across the body."""
    ends = transverse_section(hide, x)[..., 1:]
    bottom, top = ends[..., 1].min(), ends[..., 1].max()
    (y1, z1), (y2, z2) = np.moveaxis(ends - [0, (bottom + top) / 2], 0, -1)
    return bottom, top, np.ptp(ends[..., 0]), np.abs(y1 * z2 - y2 * z1).sum() / 2


def inside_angle(data, leg):
    upper, middle, lower = (data.body(f"{leg}_{part}").xpos for part in ("upper", "lower", "foot"))
    thigh, shin = upper - middle, lower - middle
    return np.degrees(np.arccos(thigh @ shin / np.linalg.norm(thigh) / np.linalg.norm(shin)))


@pytest.fixture(scope="module")
def measured(model, standing, hide):
    hip, knee, ankle, shoulder, elbow, wrist = (
        place(standing, f"{leg}_{part}") for leg in ("lh", "lf") for part in ("upper", "lower", "foot")
    )
    forward = [standing.body("lh_upper").xpos[0], 0, 0]
    beak, tail_tip = (standing.site(name).xpos - forward for name in ("snout", "tail_tip"))
    points = hide.reshape(-1, 3)
    widest = points[points[:, 1].argmax()]
    under = points[(points[:, 0] > 0) & (points[:, 0] < shoulder[0])]
    middle_of_tail = np.mean(cut(hide, -1.24)[:2])
    center = standing.subtree_com[model.body("torso").id] - forward
    weight = {model.body(i).name: model.body_mass[i] for i in range(model.nbody)}
    # The compiled model adds the head to the neck, so its weight comes from the file.
    (head,) = ET.parse(MODEL_PATH).iterfind(".//geom[@name='axial_collision_skull']")
    return {
        "hip joints above the ground": hip[2],
        "shoulder joints above the ground": shoulder[2],
        "shoulder joints ahead of the hip joints": shoulder[0],
        "between the hip joints": 2 * hip[1],
        "between the shoulder joints": 2 * shoulder[1],
        "hip joint to knee joint": np.linalg.norm(hip - knee),
        "knee joint to ankle joint": np.linalg.norm(knee - ankle),
        "shoulder joint to elbow joint": np.linalg.norm(shoulder - elbow),
        "elbow joint to wrist joint": np.linalg.norm(elbow - wrist),
        "ankle joints above the ground": ankle[2],
        "wrist joints above the ground": wrist[2],
        "inside angle of the knee": inside_angle(standing, "lh"),
        "inside angle of the elbow": inside_angle(standing, "lf"),
        "knee ahead of the hip joint": knee[0],
        "elbow behind the shoulder joint": shoulder[0] - elbow[0],
        "ankles beside the midline": ankle[1],
        "wrists beside the midline": wrist[1],
        "beak to tail tip": beak[0] - tail_tip[0],
        "beak ahead of the hip joints": beak[0],
        "beak above the ground": beak[2],
        "tail tip behind the hip joints": -tail_tip[0],
        "tail tip above the ground": tail_tip[2],
        "middle of the tail 1.24 m behind the hip joints": middle_of_tail,
        "top of the back": points[:, 2].max(),
        "lowest place of the belly": under[:, 2].min(),
        "greatest width, over the front corners of the hip blades": 2 * widest[1],
        "greatest width ahead of the hip joints": widest[0],
        "width of the head": 2 * points[points[:, 0] > beak[0] - 0.335][:, 1].max(),
        "highest plate above the ground": standing.site("plate_apex").xpos[2],
        "weight": model.body_mass.sum(),
        "each hind limb": sum(weight[f"lh_{part}"] for part in ("upper", "lower", "foot")),
        "each forelimb": sum(weight[f"lf_{part}"] for part in ("upper", "lower", "foot")),
        "head": float(head.attrib["mass"]),
        "center of mass ahead of the hip joints": center[0],
        "center of mass below the hip joints": hip[2] - center[2],
    }


@pytest.mark.parametrize("name", PROPORTIONS)
def test_each_proportion_lies_in_its_range_and_close_to_the_best_value(measured, name):
    best, low, high, close = PROPORTIONS[name]
    assert low - 1e-4 <= measured[name] <= high + 1e-4
    assert measured[name] == pytest.approx(best, abs=close)


@pytest.mark.parametrize("x", CUTS)
def test_the_hide_follows_the_cuts_drawn_round_the_bones(hide, x):
    bottom, top, width, area = cut(hide, x)
    np.testing.assert_allclose((bottom, top, width), CUTS[x][:3], atol=0.01)
    assert area == pytest.approx(CUTS[x][3], rel=0.05)


@pytest.mark.parametrize("x", SHAPES)
def test_hips_and_shoulders_have_the_shape_of_the_bones_under_them(hide, x):
    bottom, top, *_ = cut(hide, x)
    ends = transverse_section(hide, x)[..., 1:]
    for share, width in zip(SHARES, SHAPES[x], strict=True):
        across = edge_crossings(ends[:, 0], ends[:, 1], 1, bottom + share * (top - bottom))
        assert across[:, 0].max() == pytest.approx(width, abs=0.012), share


def test_neck_and_tail_bend_midway_between_two_vertebrae(model, standing, hide):
    hips = standing.body("lh_upper").xpos[0]
    for body, vertebrae in VERTEBRAE.items():
        first, count = model.body(body).jntadr[0], model.body(body).jntnum[0]
        assert count > 0
        for joint in range(first, first + count):
            x, y, z = standing.xanchor[joint] - [hips, 0, 0]
            np.testing.assert_allclose((x, y, z), np.insert(np.mean(vertebrae, axis=0), 1, 0), atol=0.002)
            bottom, top, *_ = cut(hide, x)
            assert bottom < z < top


@pytest.mark.parametrize("leg", STOPS)
def test_knee_and_elbow_stop_where_those_of_a_relative_do(model, leg):
    data = mujoco.MjData(model)
    joint = model.joint(f"{leg}_flex")
    found = []
    for stop in joint.range:
        data.qpos[joint.qposadr[0]] = stop
        mujoco.mj_kinematics(model, data)
        found.append(inside_angle(data, leg))
    np.testing.assert_allclose(sorted(found), STOPS[leg], atol=0.1)


def test_the_hidden_bodies_stay_close_to_the_hide(model, standing, hide):
    """Nine ellipsoids carry the weight of trunk, neck, head and tail, and touch the ground in place of the hide."""
    hips = standing.body("lh_upper").xpos[0]
    bodies = [standing.geom(i) for i in range(model.ngeom) if model.geom(i).name.startswith("axial_collision_")]
    assert len(bodies) == 9
    centers = np.array([body.xpos for body in bodies]) - [hips, 0, 0]
    turns = np.array([body.xmat.reshape(3, 3) for body in bodies])
    radii = np.array([model.geom(body.id).size for body in bodies])
    shapes = np.einsum("nij,nj,nkj->nik", turns, radii**2, turns)
    for x in np.arange(-2.85, 2.75, 0.05):
        ahead = x - centers[:, 0]
        left = 1 - ahead**2 / shapes[:, 0, 0]
        # Where no body is cut, the nearest one stands for the row.
        here = left > 0 if (left > 0).any() else left == left.max()
        share = np.sqrt(np.maximum(left[here], 0))
        width = np.sqrt(shapes[here, 1, 1]) * share
        middle = centers[here, 2] + shapes[here, 0, 2] / shapes[here, 0, 0] * ahead[here]
        height = np.sqrt(shapes[here, 2, 2] - shapes[here, 0, 2] ** 2 / shapes[here, 0, 0]) * share
        bottom, top, whole_width, _ = cut(hide, x)
        found = (width.max(), (middle + height).max(), (middle - height).min())
        np.testing.assert_allclose(found, (whole_width / 2, top, bottom), atol=HULL_TOLERANCE_M, err_msg=f"{x:.2f}")


def test_each_body_has_the_weight_of_its_flesh_bones_and_plates(model):
    """The hand is lighter because the model has it straight ahead, and the evidence measures the box round a turned one."""
    for body, weight in PARTS.items():
        assert model.body(body).mass[0] == pytest.approx(weight, rel=0.03, abs=0.7), body


def test_two_thirds_of_the_weight_rest_on_the_hind_feet(model):
    at_rest = summarize(trial(model, walking=False, seconds=4), walking=False, start=2.0)
    assert HIND_LOAD[0] <= at_rest["hind_load_fraction"] <= HIND_LOAD[1]


def test_the_springs_of_neck_and_tail_follow_the_weight_they_hold(model, standing):
    inertia = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, standing, inertia)
    sprung = [model.joint(i).name for i in range(model.njnt) if model.jnt_stiffness[i] > 0]
    assert sorted(sprung) == sorted(DAMPING_SHARE)
    for name, share in DAMPING_SHARE.items():
        joint = model.joint(name)
        turn, stiffness = joint.dofadr[0], joint.stiffness[0]
        if name.endswith("pitch"):
            assert 1.9 < np.degrees(abs(standing.qfrc_bias[turn]) / stiffness) < 2.5, name
        critical = 2 * np.sqrt(stiffness * inertia[turn, turn])
        assert joint.damping[0] / critical == pytest.approx(share, abs=0.01), name


def test_every_foot_reaches_its_place_over_the_whole_walk(model):
    """Settling, the first steps and three full strides, without a joint closer than 5 degrees to its stop."""
    data = mujoco.MjData(model)
    controller = WalkController(model)
    low, high = np.moveaxis(model.jnt_range[model.dof_jntid[controller.vidx]], -1, 0)
    for time in np.arange(0, START + 4 * PERIOD, 0.02):
        feet, root, *_ = controller._trajectory(time)
        angles = controller._targets(feet, root)
        assert np.degrees(np.minimum(angles - low, high - angles)).min() > 5, time
        data.qpos[:3] = root
        data.qpos[controller.qidx] = angles
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(data.site_xpos[controller.sites], feet, atol=0.001, err_msg=f"{time:.2f} s")


def test_the_left_and_the_right_side_are_mirror_images(model, standing):
    def turned(turn, size):
        return turn @ np.diag(size) @ turn.T

    pairs = [(leg, leg.replace("l", "r", 1)) for leg in FEET if leg.startswith("l")]
    for left, right in ((f"{a}_{part}", f"{b}_{part}") for a, b in pairs for part in ("upper", "lower", "foot")):
        one, other = model.body(left), model.body(right)
        np.testing.assert_allclose(standing.body(right).xpos, standing.body(left).xpos * MIRROR, atol=1e-9)
        np.testing.assert_allclose(standing.body(right).xipos, standing.body(left).xipos * MIRROR, atol=1e-6)
        assert other.mass[0] == pytest.approx(one.mass[0], rel=1e-6)
        inertia = [turned(standing.body(name).ximat.reshape(3, 3), model.body(name).inertia) for name in (left, right)]
        np.testing.assert_allclose(inertia[1], inertia[0] * np.outer(MIRROR, MIRROR), atol=1e-4, err_msg=left)
        for joint in range(one.jntnum[0]):
            ranges = model.jnt_range[[one.jntadr[0] + joint, other.jntadr[0] + joint]]
            np.testing.assert_array_equal(*ranges)
    for name in ("neck", "tail_1", "tail_2", "tail_3", "tail_4"):
        assert standing.body(name).xpos[1] == 0
    # The plates stand in turn left and right, and both rows weigh about the same.
    assert abs(standing.subtree_com[model.body("torso").id][1]) < 0.002
