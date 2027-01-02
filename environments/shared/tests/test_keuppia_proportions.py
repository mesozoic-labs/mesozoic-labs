"""The simulated and the drawn Keuppia levante keep the proportions that its fossils and living octopuses support.

One flattened fossil, the holotype MSNM i26320a, shows the mantle, the head and all eight arms. The lengths of the body
and the arms are measured on it. How wide and high the living body was, how thick its arms were and how much water moved
with it are estimates or choices, because the stone keeps no thickness. The size of the eyeballs follows from the
holotype. Two rows of suckers show on a second fossil, LI2011. Pupils, lids, lips, funnel and the shape of a sucker are
taken from living octopuses.

Millimeters. x points away from the mantle, y to the animal's left and z up. The model sits with its mouth down and its
arms spread flat. Its head bends down from the axis of the body to the mouth, the middle of the ring on which the arms
stand.

Sources:

- Lengths, width on the stone and the four pairs of arms: the photograph of the holotype in Fuchs 2020, figure 31,
  doi:10.17161/to.vi.14661, with the labeled drawing of Fuchs, Bracchi and Weis 2009,
  doi:10.1111/j.1475-4983.2008.00828.x, laid over it. The scale follows the size of the mantle quoted from the paper of
  2009, 112 x 63 mm. Only figures of that paper could be opened. The ruler in the photograph makes the lengths 2 to 3%
  smaller.
- Living width: the mantle of 62.6 mm on the stone, made round again with the same girth. Widths of living octopuses:
  Amor et al. 2014, doi:10.1371/journal.pone.0098982; Gonzalez-Gomez et al. 2018, doi:10.7717/peerj.6015; Zheng et al.
  2022, doi:10.3897/zookeys.1121.86264.
- Eyeballs: the eye capsules in the drawing of 2009, 14.2 and 15.6 mm long. Opening and pupil: living Octopus vulgaris in
  Hanke and Kelber 2020, doi:10.3389/fphys.2019.01637, and Soto et al. 2020, doi:10.3389/fphys.2020.01112.
- Two rows of suckers and the lag of one behind the other: photographs of LI2011 in ultraviolet light in Donovan and Fuchs
  2016, doi:10.17161/to.v0i0.5675, figure 8c, and in Fuchs, Hoffmann and Klug 2021, doi:10.1186/s13358-021-00241-z,
  figure 1k. Their sizes: one curve through the published 5 mm at the base of an arm, the photograph of 2020 and the
  discs of LI2011. Their number follows from size and spacing. Living octopuses have 103 to 302 on an arm, by the three
  papers on their widths.
- Funnel: living octopuses in Jimenez-Badillo et al. 2021, doi:10.3897/zookeys.1012.55718, and Zheng et al. 2022.

The sculpted animal in the repository mesozoic-labs/mesozoic-skins keeps its own numbers, with their sources, in
keuppia_levante/sculpt/adult.json.
"""

from itertools import combinations

import mujoco
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from environments.keuppia_levante.anatomical.build import MODEL_PATH
from environments.keuppia_levante.anatomical.proportions import FUNNEL as FUNNEL_LINE
from environments.keuppia_levante.anatomical.swim import JET_N, apply_action, load_swimmer, trim_command
from environments.keuppia_levante.anatomical.validate import run_trial, tension_command
from environments.shared.motion.hydrodynamics import AddedMass
from environments.shared.motion.swim_screen import limits

from .test_nanaimoteuthis_proportions import content, drawn, section

#: Value, lowest and highest. Measured on the holotype. The four arms that reach their tips have a mean of 187.3, and 188
#: was kept.
REAR_TO_EYES, REAR_TO_MOUTH, MOUTH_TO_ARM_TIP = (112.3, 109, 116), (128.0, 124, 132), (188.0, 180, 195)
#: The sum of the last two: the animal stretched out. An estimate.
WHOLE_ANIMAL = (316.0, 304, 327)
#: The width of the living body is estimated. Its height, 0.84 of the width, is chosen.
WIDTH, HEIGHT = (50.0, 43, 63), (42.0, 36, 53)
#: Thickness of an arm at shares of its length from the mouth. Estimated.
ARM_THICKNESS = {0: (9.4, 8.6, 10.0), 0.25: (8.5, 7.2, 9.4), 0.5: (5.4, 4.6, 6.2), 0.75: (3.6, 3.0, 4.1)}
#: Cubic centimeters. Estimated.
BODY_VOLUME, ARM_VOLUME = (141.8, 100, 212), (5.53, 4.2, 6.6)
#: Kilograms that move when the animal swims, with the water inside its mantle. Estimated.
MOVING_MASS = (0.204, 0.13, 0.29)

#: The living mantle and head of the stretched animal from the rear end to the mouth, estimated: x, half width, half
#: height. The mouth is at x 0.
OUTLINE = np.array(
    [
        (-128, 0, 0),
        (-127.5, 4.4, 3.7),
        (-126.5, 8.2, 6.9),
        (-125, 11.1, 9.3),
        (-122, 14.8, 12.4),
        (-118, 17.7, 14.9),
        (-113, 19.8, 16.7),
        (-106, 22.0, 18.5),
        (-98, 23.9, 20.1),
        (-88, 25.0, 21.0),
        (-78, 24.3, 20.4),
        (-68, 22.7, 19.1),
        (-58, 20.9, 17.6),
        (-48, 19.6, 16.5),
        (-40, 19.0, 16.2),
        (-32, 18.2, 15.6),
        (-24, 17.7, 15.3),
        (-15.6, 18.2, 15.7),
        (-8, 17.1, 15.8),
        (0, 16.4, 16.1),
    ]
)
#: One ellipsoid of the right length, width, height and volume cannot follow so blunt a body more closely.
HULL_TOLERANCE_MM = 5.0

#: Left and right arm of each pair, and its place on the ring in degrees from the front. Pair I belongs to the back of
#: the animal, pair IV to its belly. The fossil shows the pairs. The ring and the even spacing are chosen.
PAIRS = {"I": (0, 7, 22.5), "II": (1, 6, 67.5), "III": (2, 5, 112.5), "IV": (3, 4, 157.5)}
RING = np.array([14.0, 18.0, 0.0])
MOUTH = np.array([-14.0, 0.0, 0.0])
ARMS, LINKS = range(8), range(10)
MIRROR = np.array([1, -1, 1])

#: The animal is drawn as it sits, with the axis of its body this far above the middle of its arms. Chosen.
AXIS_Z = 15.0
#: From the rear end to the widest place, measured. Width of the narrowest place as a share of the widest one, measured
#: on the stone: mantle and head pass into each other without a neck.
REAR_TO_WIDEST, NARROWEST = (40.0, 36, 45), (0.70, 0.66, 0.74)
#: Middle of the left eyeball and its diameter, width over both eyes, and how far each stands out from the side of the
#: head. Estimated.
EYE, EYEBALL = np.array([-15.6, 13.0, 23.0]), (15.0, 14.0, 15.6)
OVER_THE_EYES, EYE_BULGE = (42.0, 40, 43.3), (2.8, 2, 4)
#: Width and height of the opening in the skin and of the pupil, a level bar that widens to 2.3 mm at its ends.
#: Estimated.
EYE_OPENING, PUPIL = ((10.5, 9, 12.8), (8.0, 6, 10)), ((7.2, 6, 9), (1.2, 0.5, 1.9))
PUPIL_ENDS = 2.3
#: The eyes look sideways and this many degrees upward. Chosen.
GAZE = (10.0, 0, 20)
#: Length of the funnel outside the body, its width at the root and at the tip, and its wall. Chosen.
FUNNEL_LENGTH, FUNNEL_WIDTH, FUNNEL_WALL = (20.8, 13, 34), (15.0, 9.0), 0.9
#: Width of the dark opening between the lips. Estimated.
MOUTH_OPENING = (2, 4)
#: Diameter of a sucker at distances from the mouth, on an arm of 188 mm. Estimated, 30% either way.
SUCKERS = np.array(
    [
        (8, 3.75),
        (18.6, 4.94),
        (27.8, 4.56),
        (37, 4.1),
        (46, 3.7),
        (55, 3.3),
        (65, 2.8),
        (74, 2.45),
        (83, 2.2),
        (92, 2.0),
        (101, 1.8),
        (120, 1.55),
        (147, 1.15),
        (166, 0.85),
        (184, 0.35),
    ]
)
LARGEST_SUCKER, SUCKERS_PER_ROW = (4.94, 3.5, 6.4), (98, 66, 141)
#: From one sucker to the next in its row, in diameters, and how far the second row lags behind the first, as a share of
#: this distance. Distance between the stalks of the two rows, in diameters. Estimated.
SUCKER_SPACING, SUCKER_LAG, STALKS_APART = (1.2, 1.0, 1.8), (0.33, 0.08, 0.5), (0.87, 0.55, 1.4)
#: Distance of the first sucker from the mouth, and height of the rims over the skin in diameters. Chosen. The evidence
#: prefers a height of 0.65. proportions.py says why the model stays lower.
FIRST_SUCKER, SUCKER_HEIGHT = (8.0, 6, 14), (0.5, 0.4, 1.0)


@pytest.fixture(scope="module")
def tabletop():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture(scope="module")
def rest(tabletop):
    data = mujoco.MjData(tabletop)
    mujoco.mj_forward(tabletop, data)
    return data


@pytest.fixture(scope="module")
def swimmer():
    return load_swimmer()


def within(value, evidence, close):
    """Inside the range of the evidence and close to its best value."""
    best, low, high = evidence
    return low <= value <= high and value == pytest.approx(best, abs=close)


def on_crown(data, places):
    """Millimeters from the middle of the arm crown, which stands upright in the rest pose."""
    return 1000 * (np.asarray(places) - data.body("arm_crown").xpos)


def rear_end(data):
    return on_crown(data, data.site("mantle_rear").xpos)


def arm_joints(data, arm):
    """The ten joints of an arm and its tip."""
    return on_crown(data, [*(data.body(f"arm{arm}_{i}").xpos for i in LINKS), data.site(f"arm{arm}_tip").xpos])


def from_the_mouth(points):
    """Distance from the mouth along an arm to each of its points."""
    return np.cumsum(np.linalg.norm(np.diff([MOUTH, *points], axis=0), axis=1))


def along_the_arm(data, arm, points):
    """Distance from the mouth along the middle of an arm to the place next to each point.

    The drawn arms are smooth and touch the line through the joints halfway between two of them.
    """

    def halfway(row):
        """Both ends, and between them the middles of all neighbors."""
        return np.concatenate([row[:1], (row[1:] + row[:-1]) / 2, row[-1:]])

    joints = arm_joints(data, arm)
    along = np.concatenate([[0], from_the_mouth(joints)])
    line = CubicSpline(halfway(along), halfway(np.array([MOUTH, *joints])))
    places = np.linspace(0, along[-1], 20000)
    return places[cKDTree(line(places)).query(points)[1]]


def arm_parts(model, arm):
    """The ten capsules of an arm, its ten bodies and its twenty joints."""
    capsules = [model.geom(f"arm{arm}_{i}_skin").id for i in LINKS]
    joints = [model.joint(f"arm{arm}_{i}_{axis}").id for i in LINKS for axis in ("yaw", "pitch")]
    return capsules, model.geom_bodyid[capsules], joints


def eye(model, side):
    """The middle of the drawn iris on one side."""
    skin = model.skin("irises_iris")
    points = 1000 * (model.skin_vert[skin.vertadr[0] :][: skin.vertnum[0]] - model.body("arm_crown").pos)
    return points[side * points[:, 1] > 0].mean(axis=0)


def gap(model, data, arm, other):
    """Room between two arms, counted up to 20 mm and negative where they overlap."""
    pairs = ((i, j) for i in arm_parts(model, arm)[0] for j in arm_parts(model, other)[0])
    return 1000 * min(mujoco.mj_geomDistance(model, data, i, j, 0.020, None) for i, j in pairs)


def drag(model, axis, speed):
    """Newtons on the resting shape towed along one axis, and the point of their line nearest to the crown."""
    data = mujoco.MjData(model)
    data.qvel[axis] = speed
    mujoco.mj_forward(model, data)
    force, torque = data.qfrc_fluid[:3], data.qfrc_fluid[3:6]
    return -force[axis], 1000 * np.cross(force, torque) / (force @ force)


def test_one_ellipsoid_stands_for_the_mantle_and_head(tabletop, rest):
    center, halves = 1000 * tabletop.geom("mantle").pos, 1000 * tabletop.geom("mantle").size
    np.testing.assert_allclose(rest.geom("mantle").xmat, np.eye(3).ravel(), atol=1e-12)
    np.testing.assert_allclose(rear_end(rest), center - [halves[0], 0, 0], atol=1e-9)
    # Behind the eyes the stretched and the sitting animal are the same, so its rear end keeps its place.
    np.testing.assert_allclose(rear_end(rest)[:2], OUTLINE[0, :2], atol=1e-9)
    assert within(2 * halves[1], WIDTH, 0.01)
    assert within(2 * halves[2], HEIGHT, 0.01)
    x, *outline = OUTLINE.T
    volume = 4 / 3 * np.pi * np.prod(halves) / 1000
    assert within(volume, BODY_VOLUME, 1.5)
    slabs = np.pi * np.prod(outline, axis=0)
    assert volume == pytest.approx(trapezoid(slabs, x) / 1000, rel=0.01)
    assert center[0] == pytest.approx(trapezoid(slabs * x, x) / trapezoid(slabs, x), abs=3)
    sections = np.sqrt(1 - ((x - center[0]) / halves[0]) ** 2) * halves[1:, None]
    behind_the_eyes = x < -15
    assert np.abs(sections - outline)[:, behind_the_eyes].max() < HULL_TOLERANCE_MM


def test_the_published_mantle_length_ends_at_the_eyes(tabletop, rest):
    for side in (1, -1):
        assert within(eye(tabletop, side)[0] - rear_end(rest)[0], REAR_TO_EYES, 0.2)


def test_the_stretched_animal_is_316_mm_long(tabletop, rest):
    """Along x the sitting animal is shorter, because its head bends down to the mouth."""
    rear = rear_end(rest)
    bend = np.array([eye(tabletop, 1)[0], *rear[1:]])
    body = np.linalg.norm(bend - rear) + np.linalg.norm(MOUTH - bend)
    arms = [from_the_mouth(arm_joints(rest, arm))[-1] for arm in ARMS]
    assert within(body, REAR_TO_MOUTH, 1)
    assert all(within(arm, MOUTH_TO_ARM_TIP, 1.5) for arm in arms)
    assert within(np.mean(arms), MOUTH_TO_ARM_TIP, 0.1)
    assert within(body + np.mean(arms), WHOLE_ANIMAL, 1)


def test_four_pairs_of_arms_ring_the_mouth_and_none_is_on_the_midline(rest):
    for pair, (left, right, angle) in PAIRS.items():
        base = MOUTH + RING * [np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0]
        assert base[1] > 6, pair
        np.testing.assert_allclose(arm_joints(rest, left)[0], base, atol=1e-4, err_msg=pair)
        np.testing.assert_allclose(arm_joints(rest, right)[0], base * MIRROR, atol=1e-4, err_msg=pair)


def test_the_arms_of_a_pair_are_mirror_images_apart_from_the_straight_one(rest):
    for pair, (left, right, angle) in PAIRS.items():
        one, other = arm_joints(rest, left), arm_joints(rest, right) * MIRROR
        for points in (one, other) if left else (other,):
            first = points[1] - points[0]
            # The first link points away from the mouth.
            assert np.degrees(np.arctan2(first[1], first[0])) == pytest.approx(angle, abs=1e-4), pair
        if left:
            np.testing.assert_allclose(one, other, atol=1e-6, err_msg=pair)
    # Left arm I carries the tendons. It lies straight and points ahead, beside the midline.
    straight = arm_joints(rest, 0)
    np.testing.assert_allclose(straight[:, 1:], np.tile(straight[0, 1:], (11, 1)), atol=1e-9)
    assert np.all(np.diff(straight[:, 0]) > 0)


def test_all_eight_arms_are_alike_and_have_the_estimated_thickness(tabletop, rest):
    capsules, bodies, joints = map(np.array, zip(*(arm_parts(tabletop, arm) for arm in ARMS)))
    dofs = tabletop.jnt_dofadr[joints]
    for values in (
        tabletop.geom_size[capsules],
        tabletop.body_mass[bodies],
        tabletop.jnt_stiffness[joints],
        tabletop.dof_damping[dofs],
    ):
        np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
    thickness = 2000 * tabletop.geom_size[capsules[0], 0]
    for arm in ARMS:
        along = from_the_mouth(arm_joints(rest, arm))
        for share, evidence in ARM_THICKNESS.items():
            measured = np.interp(share * along[-1], (along[1:] + along[:-1]) / 2, thickness)
            assert within(measured, evidence, 0.6), (arm, share)
    # The mass of each link is that of a cylinder with a density of 1050 kg per cubic meter.
    assert within(1e6 * tabletop.body_mass[bodies[0]].sum() / 1050, ARM_VOLUME, 0.6)


def test_the_arms_have_room_beside_each_other(tabletop, rest):
    assert not rest.ncon
    assert min(gap(tabletop, rest, arm, other) for arm, other in combinations(ARMS, 2)) > 3
    # The belly lies on the bases of the hind arms, pair IV. Everything else stays outside the body.
    body = tabletop.geom("mantle").id
    for arm in ARMS:
        links = arm_parts(tabletop, arm)[0]
        outside = [1000 * mujoco.mj_geomDistance(tabletop, rest, link, body, 0.2, None) for link in links]
        base = 3 if arm in PAIRS["IV"] else 0
        assert min(outside) > -6.5 and min(outside[base:]) > 2, arm
    # The pulled arm passes no neighbor closely either.
    room = []
    run_trial(tabletop, on_frame=lambda model, data: room.extend(gap(model, data, 0, arm) for arm in ARMS[1:]))
    assert min(room) > 5


def test_stiffness_damping_and_pulls_follow_the_length_of_a_link(tabletop, rest):
    """A shorter piece of the same tissue bends less. The laws hold for links of 20.2 mm."""
    links = np.linalg.norm(np.diff(arm_joints(rest, 0), axis=0), axis=1)
    assert links == pytest.approx(links[0])
    scale = 20.2 / links[0]
    capsules, _, joints = arm_parts(tabletop, 0)
    share = np.repeat(tabletop.geom_size[capsules, 0], 2) / 0.005
    np.testing.assert_allclose(tabletop.jnt_stiffness[joints], scale * (0.010 * share**3 + 0.00045), rtol=1e-6)
    damping = tabletop.dof_damping[tabletop.jnt_dofadr[joints]]
    np.testing.assert_allclose(damping, scale * (0.0004 * share + 0.00002), rtol=1e-6)
    # The full pull of tendon A, and that of the other two on the way back.
    np.testing.assert_allclose(tension_command(2.0), [0.32 * scale, 0, 0], rtol=1e-6)
    np.testing.assert_allclose(tension_command(4.1), [0, 0.15 * scale, 0.15 * scale], rtol=1e-6)


def test_the_swimmer_moves_a_plausible_mass_centered_on_the_midline(swimmer):
    assert within(mujoco.mj_getTotalmass(swimmer), MOVING_MASS, 0.02)
    data = mujoco.MjData(swimmer)
    mujoco.mj_forward(swimmer, data)
    # The straight arm lies nearer to the midline than its curled partner, so the center is a little right of it.
    assert -1 < 1000 * data.body("mantle").subtree_com[1] < 0


def test_the_jet_lines_follow_the_rule_in_swim(swimmer):
    data = mujoco.MjData(swimmer)
    mujoco.mj_forward(swimmer, data)
    mass = 1000 * (data.body("mantle").subtree_com - data.body("mantle").xpos)
    forward, lateral, vertical = (1000 * swimmer.site(f"jet_{name}").pos for name in ("forward", "lateral", "vertical"))
    (_, ahead), (_, aside) = (drag(swimmer, axis, 0.04) for axis in (0, 1))
    # Each tolerance is the rounding of the typed numbers.
    np.testing.assert_allclose(forward[1:], (mass + [0, 0.55, 0.30] * (ahead - mass))[1:], atol=0.06)
    np.testing.assert_allclose(lateral[1:], [0, aside[2]], atol=0.006)
    assert lateral[0] - mass[0] > 40
    np.testing.assert_allclose(vertical[:2], mass[:2], atol=0.001)


def test_the_trim_command_holds_the_animal_level_for_ten_seconds(swimmer):
    """A jet line that misses the center of mass by a few millimeters passes the half second of test_keuppia_swim.py."""
    data = mujoco.MjData(swimmer)
    solver = AddedMass(swimmer)
    solver.forward(data)
    body = data.body("mantle")
    start = body.subtree_com.copy()
    apply_action(swimmer, data, [0, 0, trim_command(swimmer), 0], 0)
    for _ in range(round(10 / swimmer.opt.timestep)):
        solver.step(data)
    solver.forward(data)
    assert np.linalg.norm(body.subtree_com - start) < 0.0001
    assert np.degrees(np.arccos(np.clip(body.xmat[8], -1, 1))) < 0.1


def test_the_jet_can_push_the_animal_faster_than_the_fastest_command(swimmer):
    """The command stays below 80% of the speed at which the drag of the resting shape equals the whole jet."""
    force, _ = drag(swimmer, 0, limits("keuppia_levante").cruise / 0.8)
    assert force < JET_N


BODY, FUNNEL, LIPS = "mantle_head_and_crown_mantle", "funnel_mantle", "lips_cup"
IRISES, PUPILS, HIGHLIGHTS = "irises_iris", "horizontal_pupils_eye", "eye_highlights_glint"


@pytest.fixture(scope="module")
def skins(tabletop, rest):
    """Points and triangles of every skin on the resting animal."""
    found = {}
    for name in (tabletop.skin(number).name for number in range(tabletop.nskin)):
        points, triangles = drawn(tabletop, name)
        found[name] = on_crown(rest, points), triangles
    return found


def bent(model, data):
    """Points of every skin and the way out of it, as the viewer shows them in a pose."""
    mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=1000)
    options, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    mujoco.mjv_updateScene(model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
    points, out = on_crown(data, scene.skinvert.reshape(-1, 3)), scene.skinnormal.reshape(-1, 3)
    found = {}
    for number in range(model.nskin):
        first, count = model.skin_vertadr[number], model.skin_vertnum[number]
        found[model.skin(number).name] = points[first : first + count], out[first : first + count]
    return found


def above(points, skin):
    """Distance from the plane that touches a skin at its nearest point, negative inside."""
    nearest = cKDTree(skin[0]).query(points)[1]
    return ((points - skin[0][nearest]) * skin[1][nearest]).sum(axis=1)


def cubic_centimeters(skin, beyond=-1000.0):
    """Volume of a closed skin, or of the part in front of a place."""
    return content(skin, beyond=beyond) / 1000


def cups(skin):
    """Every sucker of an arm: the ring of its foot, middle and diameter of its rim, and the way it faces."""
    points, triangles = skin
    links = (triangles[:, :2].ravel(), triangles[:, 1:].ravel())
    piece = connected_components(coo_matrix((np.ones(len(links[0])), links), shape=[len(points)] * 2))[1]
    found = []
    for number in range(piece.max() + 1):
        own = np.flatnonzero(piece == number)
        # The last point is the middle of the dark hole. As many triangles meet there as each ring has points.
        rings = points[own[:-1]].reshape(-1, np.sum(triangles == own[-1]), 3)
        middles = rings.mean(axis=1)
        reach = np.linalg.norm(middles - middles[0], axis=1)
        diameter = 2 * np.linalg.norm(rings[1:] - middles[1:, None], axis=2).max()
        found.append(
            (rings[0], middles[reach.argmax()], diameter, (middles[reach.argmax()] - middles[0]) / reach.max())
        )
    return found


def test_neither_fins_nor_a_web_are_drawn(skins):
    """No known Keuppia preserves the outline of a fin or any web."""
    arms = {f"arm{arm}_{part}" for arm in ARMS for part in ("mantle", "suckers_cup")}
    assert set(skins) == {BODY, FUNNEL, LIPS, IRISES, PUPILS, HIGHLIGHTS} | arms
    # Between two arms the skin of the body ends close to the ring on which they stand.
    points = skins[BODY][0] - MOUTH
    points = points[points[:, 2] < 5]
    angle, reach = np.degrees(np.arctan2(points[:, 1], points[:, 0])), np.hypot(points[:, 0], points[:, 1])
    for middle in (-90, -45, 0, 45, 90):
        assert reach[abs(angle - middle) < 3].max() < 23, middle


def test_the_drawn_body_follows_the_outline_without_a_neck(skins):
    body = skins[BODY]
    assert body[0][:, 0].min() == pytest.approx(OUTLINE[0, 0], abs=0.05)

    def reach(x):
        """Half width to the left and to the right above the arms and the funnel, and half height up and down."""
        ends = section(body, (1, 0, 0), x).reshape(-1, 3) - [0, 0, AXIS_Z]
        aside = ends[ends[:, 2] > -5, 1]
        return np.array([aside.max(), -aside.min(), ends[:, 2].max(), -ends[:, 2].min()])

    for x, half_width, half_height in OUTLINE[1:]:
        outline = np.array([half_width, half_width, half_height, half_height])
        if x < -45:
            np.testing.assert_allclose(reach(x), outline, atol=0.1, err_msg=str(x))
        elif x < -20:
            # The bases of the hind arms hang below, the funnel lies on the right, and the eyes begin to rise.
            left, _, back, _ = reach(x) - outline
            assert -0.1 < left < 0.5 and abs(back) < 0.1, x
    places = np.linspace(-120, -25, 191)
    left = np.array([reach(x)[0] for x in places])
    widest, narrowest = left.argmax(), left[places > -88].argmin() + np.sum(places <= -88)
    assert within(places[widest] - OUTLINE[0, 0], REAR_TO_WIDEST, 1)
    assert within(2 * left[widest], WIDTH, 0.1)
    assert within(left[narrowest] / left[widest], NARROWEST, 0.02)
    assert places[narrowest] == pytest.approx(-24, abs=3)  # just behind the eyes
    # The width falls to the narrowest place and rises to the eyes, with no fold on the way.
    assert np.diff(left[widest : narrowest + 1]).max() < 0.01
    assert np.diff(left[narrowest:]).min() > -0.01


def test_the_ellipsoid_stays_close_to_the_drawn_body(tabletop, skins):
    center, halves = 1000 * tabletop.geom("mantle").pos, 1000 * tabletop.geom("mantle").size
    for x in np.linspace(-127, -17, 45):
        ends = section(skins[BODY], (1, 0, 0), x).reshape(-1, 3) - center
        _, half_width, half_height = np.sqrt(1 - ((x - center[0]) / halves[0]) ** 2) * halves
        side, back, belly = ends[ends[:, 2] > -5, 1].max(), ends[:, 2].max(), -ends[:, 2].min()
        assert side == pytest.approx(half_width, abs=HULL_TOLERANCE_MM), x
        assert back == pytest.approx(half_height, abs=HULL_TOLERANCE_MM), x
        if x < -24:  # Farther forward the arm crown hangs below the head.
            assert belly == pytest.approx(half_height, abs=HULL_TOLERANCE_MM), x


def test_the_drawn_body_has_the_volume_of_the_outline(skins):
    whole, head = cubic_centimeters(skins[BODY]), cubic_centimeters(skins[BODY], beyond=-40)
    x, half_width, half_height = OUTLINE[OUTLINE[:, 0] <= -40].T
    assert whole - head == pytest.approx(trapezoid(np.pi * half_width * half_height, x) / 1000, rel=0.01)
    # The bases of the arms and the root of the funnel belong to this skin.
    assert BODY_VOLUME[1] < whole < BODY_VOLUME[2]


@pytest.mark.parametrize("side", [1, -1])
def test_the_eyes_sit_in_the_head(skins, side):
    center, body = EYE * [1, side, 1], skins[BODY]
    iris, pupil, highlight = (
        skins[name][0][side * skins[name][0][:, 1] > 0] - center for name in (IRISES, PUPILS, HIGHLIGHTS)
    )
    # The iris is a cap of the eyeball. The pupil lies right on it, and so does the light on the wet eye.
    np.testing.assert_allclose(2 * np.linalg.norm(iris, axis=1), EYEBALL[0], atol=0.01)
    for marks in (pupil, highlight):
        assert EYEBALL[1] <= 2 * np.linalg.norm(marks, axis=1).max() <= EYEBALL[2]
    look = iris.mean(axis=0) / np.linalg.norm(iris.mean(axis=0))
    assert abs(look[0]) < 0.01 and side * look[1] > 0.9
    assert within(np.degrees(np.arcsin(look[2])), GAZE, 0.5)
    upward = np.cross([side, 0, 0], look)

    def opening(way):
        """Distance between the two lids along a line through the middle of the pupil."""
        across = np.cross(look, way)
        ends = section(body, across, center @ across).reshape(-1, 3) - center
        ends = ends[(np.linalg.norm(ends, axis=1) > EYEBALL[0] / 2) & (ends @ look > 0)] @ way
        return ends[ends > 0].min() - ends[ends < 0].max()

    for way, evidence in zip((np.array([1.0, 0, 0]), upward), EYE_OPENING):
        assert within(opening(way), evidence, 0.5)
    # The pupil is a level bar and wider at both ends.
    along, high = pupil[:, 0], pupil @ upward
    assert within(np.ptp(along), PUPIL[0], 0.05)
    assert within(np.ptp(high[abs(along) < 0.3]), PUPIL[1], 0.05)
    front, rear = (high[(sign * along > 2.4) & (sign * along < 3.3)] for sign in (1, -1))
    assert np.ptp(front) == pytest.approx(PUPIL_ENDS, abs=0.1)
    np.testing.assert_allclose([front.min(), front.max()], [rear.min(), rear.max()], atol=1e-3)


def test_the_eyes_bulge_a_little_and_carry_no_horns(skins):
    points = skins[BODY][0]
    head = points[(points[:, 0] > -30) & (points[:, 2] > 18)]  # above the funnel
    over = np.ptp(head[:, 1])
    assert within(over, OVER_THE_EYES, 1)
    side_of_the_head = np.interp(EYE[0], OUTLINE[:, 0], OUTLINE[:, 1])
    assert within(over / 2 - side_of_the_head, EYE_BULGE, 0.5)
    # Their lids rise hardly above the middle of the head.
    assert head[:, 2].max() - head[abs(head[:, 1]) < 3, 2].max() < 1


def test_the_funnel_lies_beside_the_head_on_the_right(tabletop, skins):
    points = skins[FUNNEL][0]
    assert points[:, 1].max() < -10
    middle = points.mean(axis=0)
    ahead = np.linalg.svd(points - middle, full_matrices=False)[2][0]
    ahead *= np.sign(ahead[0])  # Its tip points toward the arms.
    tip = (points @ ahead).max()

    def ring(back):
        """Middle of the funnel at a distance from its tip, its width, and the smallest distance from the middle."""
        ends = section(skins[FUNNEL], ahead, tip - back).reshape(-1, 3)
        middle = (ends.min(axis=0) + ends.max(axis=0)) / 2
        width = np.ptp(ends @ np.cross([0, 0, 1], ahead)) / np.hypot(*ahead[:2])
        return middle, width, np.linalg.norm(ends - middle, axis=1).min()

    middle, width, bore = ring(1.5)
    assert width == pytest.approx(FUNNEL_WIDTH[1], abs=0.5)
    assert width / 2 - bore == pytest.approx(FUNNEL_WALL, abs=0.3)
    # Farther back it widens, up to the place where it leaves the body.
    assert ring(18)[1] == pytest.approx(FUNNEL_WIDTH[0], abs=2)
    end = middle + 1.5 * ahead
    x, *halves = OUTLINE.T
    inside = [
        np.hypot(*((place - [0, 0, AXIS_Z])[1:] / [np.interp(place[0], x, half) for half in halves])) < 1
        for place in end - np.arange(0, 40, 0.1)[:, None] * ahead
    ]
    assert within(0.1 * np.argmax(inside), FUNNEL_LENGTH, 1.5)
    # It moves with the head.
    skin = tabletop.skin(FUNNEL)
    bones = tabletop.skin_bonebodyid[skin.boneadr[0] :][: skin.bonenum[0]]
    assert [tabletop.body(body).name for body in bones] == ["arm_crown"]


def test_lips_ring_the_mouth_in_the_middle_of_the_arms(skins):
    lips = skins[LIPS][0] - MOUTH
    away = np.hypot(lips[:, 0], lips[:, 1])
    ridge = lips[:, 2] < lips[:, 2].min() + 0.15
    np.testing.assert_allclose(lips[ridge, :2].mean(axis=0), 0, atol=0.01)
    # The dark opening goes up into the body.
    assert MOUTH_OPENING[0] <= 2 * away[lips[:, 2] > lips[ridge, 2].max() + 0.6].max() <= MOUTH_OPENING[1]
    around = skins[BODY][0] - MOUTH
    around = around[(np.hypot(around[:, 0], around[:, 1]) < 6) & (around[:, 2] < 0)]
    assert lips[ridge, 2].max() < around[:, 2].min() - 0.2


def test_the_drawn_arms_lie_on_the_simulated_ones(tabletop, rest, skins):
    for arm in ARMS:
        skin = skins[f"arm{arm}_mantle"]
        tip = arm_joints(rest, arm)[-1]
        assert np.linalg.norm(skin[0] - tip, axis=1).min() < 0.2, arm
        for capsule in arm_parts(tabletop, arm)[0][1:]:
            middle, ahead = on_crown(rest, rest.geom_xpos[capsule]), rest.geom_xmat[capsule].reshape(3, 3)[:, 2]
            ends = section(skin, ahead, ahead @ middle).reshape(-1, 3) - middle
            ends = ends[np.linalg.norm(ends, axis=1) < 12]
            radius = 1000 * tabletop.geom_size[capsule, 0]
            np.testing.assert_allclose(np.linalg.norm(ends, axis=1), radius, atol=0.5, err_msg=str(arm))


def test_two_rows_of_suckers_shrink_toward_the_tip(rest, skins):
    foot, rim, diameter, facing = zip(*cups(skins["arm0_suckers_cup"]))
    rim, diameter, facing = map(np.array, (rim, diameter, facing))
    joints = arm_joints(rest, 0)
    start, *_, end = from_the_mouth(joints)
    # Along the straight line from the mouth to the first joint, then along the straight arm.
    beyond = rim[:, 0] - joints[0, 0]
    along = np.where(beyond > 0, start + beyond, (rim - MOUTH) @ (joints[0] - MOUTH) / start)
    assert within(along.min(), FIRST_SUCKER, 0.2)
    np.testing.assert_allclose(diameter, np.interp(along / end * MOUTH_TO_ARM_TIP[0], *SUCKERS.T), rtol=0.03)
    assert within(diameter.max(), LARGEST_SUCKER, 0.1)
    # The first sucker of each row stands on the middle line of the arm.
    middle = np.argsort(along)[:2]
    aside = rim[:, 1] - joints[0, 1]
    aside[middle] = 0
    rows = [np.flatnonzero(side * aside > 0) for side in (-1, 1)]
    rows = [row[along[row].argsort()] for row in rows]
    for row in rows:
        assert within(len(row) + 1, SUCKERS_PER_ROW, 0)
        gaps = np.diff(along[row]) / (diameter[row][1:] + diameter[row][:-1]) * 2
        assert all(within(gap, SUCKER_SPACING, 0.15) for gap in gaps)
        # They face down and lean outward. The arm lies straight from here on.
        row = row[beyond[row] > 10]
        stalks = np.array([foot[number].mean(axis=0)[1] for number in row]) - joints[0, 1]
        assert all(within(2 * apart, STALKS_APART, 0.05) for apart in abs(stalks) / diameter[row])
        lean = np.degrees(np.arctan2(np.sign(stalks) * facing[row, 1], -facing[row, 2]))
        np.testing.assert_allclose(lean, 12, atol=0.5)
    first, second = (along[row][: len(row) - 1] for row in rows)
    lag = (second - first) / np.diff(along[rows[0]])
    assert within(np.median(lag), SUCKER_LAG, 0.01) and lag.min() > SUCKER_LAG[1]


def test_the_suckers_stand_on_all_arms_alike(tabletop, rest, skins):
    resting = bent(tabletop, mujoco.MjData(tabletop))
    found = [cups(skins[f"arm{arm}_suckers_cup"]) for arm in ARMS]
    places = []
    for arm, suckers in zip(ARMS, found):
        foot, rim, diameter, _ = zip(*suckers)
        np.testing.assert_allclose(np.sort(diameter), np.sort([sucker[2] for sucker in found[0]]), atol=0.005)
        # They stand as far out as on arm0, which the test above holds to the evidence. So the second row lags behind
        # the first one on every arm. Millimeters on an arm of 188 mm.
        length = from_the_mouth(arm_joints(rest, arm))[-1]
        places.append(np.sort(along_the_arm(rest, arm, rim)) * MOUTH_TO_ARM_TIP[0] / length)
        np.testing.assert_allclose(places[arm], places[0], atol=0.4, err_msg=str(arm))
        # Near the mouth they stand on the skin of the body and farther out on that of the arm. None floats and none
        # sinks in.
        under = [resting[BODY], resting[f"arm{arm}_mantle"]]
        height = np.min([above(np.array(rim), skin) for skin in under], axis=0) / diameter
        assert all(within(value, SUCKER_HEIGHT, 0.06) for value in height), arm
        feet = np.concatenate(foot)
        depth = -np.min([above(feet, skin) for skin in under], axis=0)
        assert np.all(depth > 0) and np.all(depth < 0.1 * np.repeat(diameter, [len(ring) for ring in foot])), arm
    for left, right, _ in list(PAIRS.values())[1:]:
        one, other = (np.array([sucker[1] for sucker in found[arm]]) for arm in (left, right))
        np.testing.assert_allclose(one, other * MIRROR, atol=0.05)
    # No rim cuts into another one, also where all arms meet round the mouth.
    rims, diameters = (np.array([sucker[i] for suckers in found for sucker in suckers]) for i in (1, 2))
    apart, neighbor = (column[:, 1] for column in cKDTree(rims).query(rims, k=2))
    assert np.all(apart > (diameters + diameters[neighbor]) / 2)


def test_the_arms_stay_joined_to_the_head_when_they_bend(tabletop, rest):
    """Body and arms are skins of their own. Near the base of each arm both lie on each other and bend together."""
    resting = bent(tabletop, mujoco.MjData(tabletop))
    points, out = resting[BODY]
    shared, free = {}, {}
    for arm in ARMS:
        skin, base = resting[f"arm{arm}_mantle"], arm_joints(rest, arm)[0]
        distance, partner = cKDTree(points).query(skin[0])
        same = ((skin[1] * out[partner]).sum(axis=1) > 0.8) & (abs(above(skin[0], resting[BODY])) < 0.2)
        near = np.linalg.norm(skin[0] - base, axis=1)
        both = np.flatnonzero(same & (distance < 1.2) & (near < 13))
        assert len(both) > 25, arm
        shared[arm] = both, partner[both]
        free[arm] = near > 28

    def check(model, data):
        skins = bent(model, data)
        points, out = skins[BODY]
        for arm in ARMS:
            own, partner = shared[arm]
            skin = skins[f"arm{arm}_mantle"][0]
            step = ((skin[own] - points[partner]) * out[partner]).sum(axis=1)
            assert abs(step).max() < 0.3, (arm, data.time)
            assert above(skin[free[arm]], skins[BODY]).min() > 0, (arm, data.time)

    # At rest, while the tendons pull the straight arm, and with every arm curled away from the body or down. The arms do
    # not collide with the body, so when the hind arms bend up they go into the belly.
    seen = []
    run_trial(tabletop, on_frame=lambda model, data: seen.append(data.qpos.copy()))
    poses = [np.zeros(tabletop.nq), *seen[:: len(seen) // 6]]
    for joint, angle in (("yaw", 0.2), ("pitch", 0.2)):
        pose = np.zeros(tabletop.nq)
        for arm in ARMS:
            for link in LINKS:
                # Positive yaw turns to the left.
                sign = 1 if joint == "pitch" or arm > 3 else -1
                pose[tabletop.joint(f"arm{arm}_{link}_{joint}").qposadr[0]] = sign * angle
        poses.append(pose)
    for pose in poses:
        data = mujoco.MjData(tabletop)
        data.qpos[:] = pose
        check(tabletop, data)


def test_the_bore_of_the_funnel_shows_no_skin_of_the_head(tabletop):
    """The skin of the head behind the funnel moves a little when the arm beside it bends."""
    opening, before = (np.array(row[:3]) for row in FUNNEL_LINE[:-3:-1])
    ahead = (opening - before) / np.linalg.norm(opening - before)
    for angle in (0, 0.2, 0.8):
        data = mujoco.MjData(tabletop)
        for arm in ARMS:
            data.joint(f"arm{arm}_0_pitch").qpos[0] = angle
        away = {name: points - opening for name, (points, _) in bent(tabletop, data).items()}
        # Distance from the middle line of the bore. The point nearest to it closes the bore.
        aside = {name: np.linalg.norm(np.cross(away[name], ahead), axis=1) for name in (FUNNEL, BODY)}
        end = away[FUNNEL][aside[FUNNEL].argmin()] @ ahead
        within_the_bore = aside[BODY] < FUNNEL_WIDTH[1] / 2 - FUNNEL_WALL
        assert end < -4 and (away[BODY][within_the_bore] @ ahead).max() < end - 1, angle


def test_body_and_arms_have_one_color_where_their_skins_cross(tabletop):
    """Also along the crease where the belly lies on the bases of the hind arms."""
    resting = bent(tabletop, mujoco.MjData(tabletop))

    def tone(name):
        skin = tabletop.skin(name)
        return tabletop.skin_texcoord[skin.vertadr[0] :][: skin.vertnum[0], 1]

    body = cKDTree(resting[BODY][0])
    for arm in ARMS:
        name = f"arm{arm}_mantle"
        distance, nearest = body.query(resting[name][0])
        crossing = (distance < 1) & (abs(above(resting[name][0], resting[BODY])) < 0.15)
        assert np.sum(crossing) > 25, arm
        assert abs(tone(name)[crossing] - tone(BODY)[nearest[crossing]]).max() < 0.05, arm


def test_the_drawn_skins_are_closed(skins):
    for name in (BODY, FUNNEL, *(f"arm{arm}_mantle" for arm in ARMS)):
        assert cubic_centimeters(skins[name]) > 0, name
        # Every edge joins two triangles that run along it in opposite directions.
        triangles = skins[name][1]
        edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
        there, back = (set(map(tuple, side)) for side in (edges, edges[:, ::-1]))
        assert there == back and len(there) == len(edges), name
    # The lids are sewn into the skin of the body without long triangles. Only the hidden ones behind the irises are.
    points, triangles = skins[BODY]
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    middle = points[edges].mean(axis=1)
    inside = np.min([np.linalg.norm(middle - EYE * [1, side, 1], axis=1) for side in (1, -1)], axis=0)
    long = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1) > 3.5
    assert np.all(inside[long] < EYEBALL[0] / 2)


def test_the_skins_are_bound_to_the_present_skeleton(tabletop, rest):
    """Each skin is bound at the pose the skeleton is built in, so a changed skeleton needs new skins."""
    for bone in range(tabletop.nskinbone):
        body = tabletop.skin_bonebodyid[bone]
        np.testing.assert_allclose(tabletop.skin_bonebindpos[bone], rest.xpos[body], atol=1e-6)
        np.testing.assert_allclose(tabletop.skin_bonebindquat[bone], rest.xquat[body], atol=1e-6)
