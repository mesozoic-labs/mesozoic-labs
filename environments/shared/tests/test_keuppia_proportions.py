"""The simulated Keuppia levante keeps the proportions that its fossil and living octopuses support.

One flattened fossil, the holotype MSNM i26320a, shows the mantle, the head and all eight arms. The lengths of the body
and the arms are measured on it. How wide and high the living body was, how thick its arms were and how much water moved
with it are estimates or choices, because the stone keeps no thickness.

Millimeters. x points away from the mantle, y to the animal's left and z up. The model sits with its mouth down and its
arms spread flat. Its head bends down from the axis of the body to the mouth, the middle of the ring on which the arms
stand.

Sources:

- Lengths, width on the stone and the four pairs of arms: photographs of the holotype in Donovan and Fuchs 2016,
  doi:10.17161/to.v0i0.5675, and Fuchs 2020, doi:10.17161/to.vi.14646, with the labeled drawing of Fuchs, Bracchi and
  Weis 2009, doi:10.1111/j.1475-4983.2008.00828.x, laid over them. The scale follows the size of the mantle quoted from
  the paper of 2009, 112 x 63 mm. Only figures of that paper could be opened. The ruler in the photograph makes the
  lengths 2 to 3% smaller.
- Living width: the mantle of 62.6 mm on the stone, made round again with the same girth. Widths of living octopuses:
  Amor et al. 2014, doi:10.1371/journal.pone.0098982; Gonzalez-Gomez et al. 2018, doi:10.7717/peerj.6015; Zheng et al.
  2022, doi:10.3897/zookeys.1121.86264.

The complete list of measurements will be kept with the sculpted animal in the repository mesozoic-labs/mesozoic-skins,
as keuppia_levante/sculpt/adult.json.
"""

from itertools import combinations

import mujoco
import numpy as np
import pytest

from examples.keuppia_levante.build import MODEL_PATH
from examples.keuppia_levante.swim import JET_N, apply_action, load_swimmer, trim_command
from examples.keuppia_levante.validate import run_trial, tension_command
from examples.shared.hydrodynamics import AddedMass
from examples.shared.swim_screen import limits

#: Value, lowest and highest. Measured on the holotype. The arm is the mean of the four that reach their tips.
REAR_TO_EYES, REAR_TO_MOUTH, MOUTH_TO_ARM_TIP = (112.3, 109, 116), (128.0, 124, 132), (188.0, 180, 195)
#: The sum of the last two: the animal stretched out. An estimate.
WHOLE_ANIMAL = (316.0, 305, 327)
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
    assert volume == pytest.approx(np.trapezoid(slabs, x) / 1000, rel=0.01)
    assert center[0] == pytest.approx(np.trapezoid(slabs * x, x) / np.trapezoid(slabs, x), abs=3)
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
