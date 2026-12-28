"""The skin of the Allosaurus keeps the form that was worked out for the skeleton USNM 4734.

Meters, unless a table says millimeters. x points forward from the hip joints, y to the left and z up from the ground.
An outline may lie 10 mm beside its table and a cut may differ from it by 5 percent in area. Where a limb grows out of
the trunk the skin bridges the crease between both, so cuts through such a place are left out. The flesh of trunk and
legs stands in scripts/proportions.py. Head, arms, feet and claws follow here for the left side.

How sure these numbers are: the bones in the claws of the hand are measured. The front of the lower jaw, the ribs, most
of the tail and the claws of toes II to IV are not preserved and come from other animals of the species. Skull, crest,
flesh, creases of the sole, eyeball, iris and the way the eyes look are estimates, and so are the places of nostrils
and ears. Lids, lips, pupil, the size of nostrils and ears, the thickness of skin and pads and all horn on crest and
claws are chosen.

Sources:

- Skull, crest, hands and the bones of the toes: Gilmore 1920, doi:10.5479/si.03629236.110.i, who describes this
  skeleton, and Madsen 1976, Utah Geological and Mineral Survey Bulletin 109.
- Widths of the skull, ring of the eye, outline of arms and legs: Chure and Loewen 2020, doi:10.7717/peerj.7803, on
  the related Allosaurus jimmadseni.
- Nostrils: Witmer 2001, doi:10.1126/science.1062681.
- Pads of the feet: the track of a smaller theropod, enlarged by 1.18 and laid under these joints, Razzolini et al.
  2017, doi:10.1371/journal.pone.0180289.
"""

import mujoco
import numpy as np
import pytest

from environments.allosaurus_fragilis.scripts import build_anatomy
from environments.allosaurus_fragilis.scripts.proportions import (
    LEG_FLESH,
    LEG_SQUARENESS,
    STATIONS,
    TAIL_DISTAL,
    TAIL_TIP,
    half_width,
)
from environments.shared.surface_bounds import mesh_points, transverse_section

#: How far an outline may lie beside its table, and how much a cut may differ in area.
OUTLINE, AREA = 0.010, 0.05
#: Here the thigh and the upper arm grow out of the trunk.
LIMB_ROOTS = (-0.35, 0.35), (1.05, 1.45)

#: The head has a frame in millimeters: x along the upper tooth row from the jaw joint and z up from it. The joint with
#: the neck lies at this place, and the tooth row dips forward by this angle.
NECK_JOINT, DIP = (15, 196), np.radians(2.5)
#: Cuts through the head at x: area in square centimeters, then half width and height of its outline from the middle of
#: the roof over lip and lower jaw to the throat.
HEAD = {
    10: (1096, (0, 350), (76, 332), (120, 280), (137, 235), (130, 150), (155, 49), (154, -27), (117, -67), (59, -71)),
    65: (1149, (0, 346), (65, 347), (135, 282), (138, 170), (154, 49), (150, -29), (110, -75), (56, -79), (0, -74)),
    115: (1118, (0, 305), (92, 315), (129, 306), (135, 262), (136, 121), (149, 30), (144, -38), (103, -98), (0, -97)),
    180: (899, (0, 297), (53, 299), (94, 329), (112, 104), (131, 69), (128, -34), (103, -89), (45, -108), (0, -103)),
    205: (869, (0, 296), (53, 301), (100, 339), (91, 175), (124, 75), (120, -27), (95, -88), (80, -103), (0, -101)),
    255: (747, (0, 294), (49, 298), (93, 320), (87, 232), (104, 96), (97, -13), (77, -89), (65, -99), (0, -101)),
    310: (607, (0, 291), (44, 293), (75, 305), (73, 195), (92, 107), (86, -14), (65, -76), (54, -84), (0, -86)),
    370: (517, (0, 287), (63, 294), (67, 184), (88, 100), (88, 61), (81, -8), (60, -51), (49, -58), (0, -59)),
    430: (445, (0, 283), (44, 291), (64, 153), (83, 106), (85, 46), (77, -7), (55, -33), (44, -39), (0, -40)),
    490: (379, (0, 271), (26, 276), (34, 254), (67, 147), (81, 82), (80, 45), (71, -4), (37, -31), (0, -32)),
    540: (295, (0, 254), (24, 255), (40, 173), (70, 104), (72, 53), (63, 4), (30, -23), (0, -24)),
    585: (218, (0, 235), (18, 231), (22, 189), (53, 125), (60, 59), (50, 10), (28, -10), (0, -16)),
    625: (128, (0, 201), (12, 195), (39, 125), (47, 88), (46, 58), (43, 28), (0, 13)),
}
#: Height of the crest over the eye with its horn at x, from its rear edge to its end on the nose.
CREST = {177: 327, 186: 339, 199: 341, 214: 337, 230: 330, 245: 324, 260: 318.5, 275: 315, 290: 311, 305: 306, 325: 302}
#: Eyeball, iris and pupil: middle and diameters. It looks 72 degrees outward and 4 up through lids 38 by 30 mm wide.
EYE, EYEBALL, IRIS, PUPIL, LIDS = (162, 78, 251), 55, 32, 12, (38, 30)
GAZE = np.radians(72), np.radians(4)
#: Nostril and ear: middle, half axes along and up, and how far the long one leans back.
NOSTRIL = (608, 26, 169), (14, 6.5), np.radians(30)
EAR = (-10, 127, 150), (8, 11), 0.0
#: The closed mouth: height of its line at x. It ends at x = 262 under the crest.
MOUTH = {300: 77, 345: 67, 395: 54, 440: 45, 500: 46, 540: 53, 580: 59, 620: 58}

#: Shoulder, elbow and wrist, then the flesh around both bones in the way of LEG_FLESH. The upper half of the upper arm
#: lies against the chest and has no cut of its own.
ARM = np.array([[1.310, 0.185, 1.423], [1.082, 0.255, 1.292], [1.191, 0.235, 1.070]])
ARM_FLESH = (
    ((0.75, 0.060, 0.062, 0.046, 0.051),),
    ((0.5, 0.056, 0.058, 0.042, 0.045), (0.75, 0.050, 0.050, 0.039, 0.042), (1.0, 0.048, 0.048, 0.038, 0.040)),
)
#: The palm in the middle of its bones: breadth and thickness. Then the breadth over the knuckles: best, least, most.
PALM, KNUCKLES = (0.115, 0.055), (0.125, 0.115, 0.140)
#: Joints of the fingers with half width and half height of the flesh there, from the knuckle to the joint of the claw.
FINGERS = {
    1: (((1.238, 0.235, 1.016), 0.028, 0.034), ((1.305, 0.206, 0.919), 0.022, 0.026)),
    2: (
        ((1.219, 0.235, 0.948), 0.029, 0.031),
        ((1.243, 0.215, 0.858), 0.022, 0.025),
        ((1.263, 0.174, 0.783), 0.020, 0.023),
    ),
    3: (
        ((1.186, 0.235, 0.957), 0.018, 0.020),
        ((1.189, 0.225, 0.912), 0.014, 0.016),
        ((1.190, 0.211, 0.879), 0.012, 0.014),
        ((1.192, 0.183, 0.843), 0.011, 0.013),
    ),
}
#: Horn of the hand: tip, greatest depth, depth and width in the middle.
HAND_CLAWS = {
    1: ((1.353, 0.082, 0.851), 0.070, 0.036, 0.017),
    2: ((1.274, 0.066, 0.740), 0.057, 0.029, 0.014),
    3: ((1.193, 0.105, 0.818), 0.036, 0.019, 0.010),
}
#: From here on x and y count from the base of the middle toe. Joints of the toes: half width of the flesh, and its
#: height above the joint. The first toe hangs free.
TOES = {
    1: (((-0.045, -0.112, 0.159), 0.022, 0.024), ((-0.076, -0.138, 0.104), 0.018, 0.020)),
    2: (((0.108, -0.102, 0.047), 0.0275, 0.030), ((0.183, -0.122, 0.038), 0.0295, 0.028)),
    3: (
        ((0.115, 0.000, 0.049), 0.0320, 0.033),
        ((0.205, 0.005, 0.041), 0.0335, 0.030),
        ((0.270, 0.012, 0.035), 0.0300, 0.027),
    ),
    4: (
        ((0.059, 0.095, 0.056), 0.0300, 0.029),
        ((0.111, 0.115, 0.044), 0.0315, 0.027),
        ((0.151, 0.130, 0.038), 0.0300, 0.024),
        ((0.183, 0.143, 0.034), 0.0280, 0.023),
    ),
}
#: Horn of the toes: tip, and its way from the last joint. The first claw stays 40 to 120 mm above the ground.
TOE_CLAWS = {
    1: ((-0.096, -0.159, 0.040), 0.071),
    2: ((0.299, -0.153, 0.006), 0.126),
    3: ((0.386, 0.030, 0.006), 0.123),
    4: ((0.266, 0.174, 0.006), 0.094),
}
FIRST_CLAW_CLEARANCE = 0.040, 0.120
#: Middles of the pads: the heel under the base of the outer toe, two under toe II, three under toe III, three more
#: under toe IV. Under the bases of toes II and III the sole is hollow.
PADS = {
    "heel": ((-0.020, 0.064),),
    "II": ((0.108, -0.102), (0.197, -0.126)),
    "III": ((0.115, 0.0), (0.200, 0.005), (0.287, 0.014)),
    "IV": ((0.059, 0.095), (0.111, 0.115), (0.170, 0.138)),
}
HOLLOWS = (-0.005, -0.072), (0.0, 0.0)


def surfaces(model, data):
    """Points and triangles of every skin as they are drawn; x counts from the hip joint."""
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + 100)
    options = mujoco.MjvOption()
    options.skingroup[:] = 1
    mujoco.mjv_updateScene(model, data, options, None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
    points = scene.skinvert.reshape(-1, 3).astype(float) - [data.body("l_thigh").xpos[0], 0, 0]
    nets = {}
    for i in range(model.nskin):
        first, face = model.skin_vertadr[i], model.skin_faceadr[i]
        faces = model.skin_face[face : face + model.skin_facenum[i]]
        nets[model.skin(i).name] = points[first : first + model.skin_vertnum[i]], faces
    return nets


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("allosaurus")
    build_anatomy.write(path)
    return path


@pytest.fixture(scope="module")
def home(folder):
    model = mujoco.MjModel.from_xml_path(str(folder / build_anatomy.MODEL_NAME))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture(scope="module")
def skin(home):
    return surfaces(*home)


def corners(skin, *names):
    """The triangles of some nets as places in space."""
    return np.concatenate([skin[name][0][skin[name][1]] for name in names])


def volume(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.sum(a * np.cross(b, c)) / 6


def section(triangles, origin=(0, 0, 0), axes=np.eye(3)):  # noqa: B008
    """The cut through a place square to the first axis: pieces of its edge that run around the flesh in one sense."""
    turned = (triangles - origin) @ np.transpose(axes)
    pieces = transverse_section(turned, 1e-6)[:, :, 1:].copy()
    behind = turned[:, :, 0] <= 1e-6
    a, b, c = turned[behind.any(axis=1) & ~behind.all(axis=1)].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)[:, 1:]
    along = pieces[:, 1] - pieces[:, 0]
    against = along[:, 0] * normals[:, 1] > along[:, 1] * normals[:, 0]
    pieces[against] = pieces[against, ::-1]
    return pieces


def ring(outline):
    """The pieces of a closed outline that is given by its points."""
    return np.stack([outline, np.roll(outline, -1, axis=0)], axis=1)


def area(pieces):
    return abs(np.sum(pieces[:, 0, 0] * pieces[:, 1, 1] - pieces[:, 0, 1] * pieces[:, 1, 0])) / 2


def gaps(points, pieces):
    """The way from every point to the nearest piece of an outline."""
    start, along = pieces[:, 0], pieces[:, 1] - pieces[:, 0]
    square = np.maximum(np.sum(along**2, axis=1), 1e-18)
    share = np.clip(np.sum((points[:, None] - start) * along, axis=2) / square, 0, 1)
    return np.linalg.norm(points[:, None] - start - share[..., None] * along, axis=2).min(axis=1)


def assert_same_cut(pieces, outline, place):
    """The cut lies along the outline everywhere, and the outline along the cut, and both hold the same area."""
    for points, other in ((outline[:, 0], pieces), (pieces[:, 0], outline)):
        off = gaps(points, other)
        assert off.max() < OUTLINE, (place, points[off.argmax()], off.max())
    assert area(pieces) == pytest.approx(area(outline), rel=AREA), place


def crossings(triangles, start, way):
    """Where a ray meets closed nets, and whether it leaves (1) or enters (-1) one there."""
    a, b, c = triangles.transpose(1, 0, 2)
    b, c, off = b - a, c - a, np.asarray(start) - a + (1.1e-7, 1.7e-7, 2.3e-7)  # never exactly through an edge
    p, q = np.cross(way, c), np.cross(off, b)
    size = np.sum(b * p, axis=1)
    size[size == 0] = 1e-30
    u, v, far = np.sum(off * p, axis=1) / size, q @ np.asarray(way) / size, np.sum(c * q, axis=1) / size
    hit = np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0))
    hit = hit[np.argsort(far[hit])]
    return far[hit], np.where(size[hit] < 0, 1, -1)


def reach(triangles, start, way):
    """How far a ray runs from a place inside of closed nets until it has left all of them."""
    far, leaving = crossings(triangles, start, way)
    around = leaving.sum() - np.cumsum(leaving)
    assert leaving.sum() > 0, (start, "lies outside of the skin")
    return far[np.flatnonzero(around <= 0)[0]]


def unit(v):
    return np.asarray(v, dtype=float) / np.linalg.norm(v)


def in_head(data, points):
    """From the world to the frame of the head."""
    x, y, z = np.moveaxis(points + [data.body("l_thigh").xpos[0], 0, 0] - data.body("head").xpos, -1, 0) * 1000
    c, s = np.cos(DIP), np.sin(DIP)
    return np.stack([x * c - z * s + NECK_JOINT[0], y, x * s + z * c + NECK_JOINT[1]], axis=-1)


@pytest.fixture(scope="module")
def head(home, skin):
    """The triangles of the hide in the frame of the head."""
    triangles = corners(skin, "axial_hide")
    return in_head(home[1], triangles[triangles[:, :, 0].min(axis=1) > 2.0])


def oval(home, name):
    """Middle, half axes and turn of an ellipsoid of the head, in the frame of the head."""
    model, data = home
    geom = model.geom(name)
    middle = in_head(data, data.geom_xpos[geom.id] - [data.body("l_thigh").xpos[0], 0, 0])
    return middle, 1000 * geom.size, data.geom_xmat[geom.id].reshape(3, 3)


def test_every_skin_is_a_closed_net_with_its_outside_out(skin):
    for name, (points, faces) in skin.items():
        edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        assert len(np.unique(edges, axis=0)) == len(edges), (name, "has an edge twice in one direction")
        assert set(map(tuple, edges)) == set(map(tuple, edges[:, ::-1])), (name, "has an open edge")
        assert len(np.unique(faces)) == len(points), (name, "has loose points")
        assert volume(points[faces]) > 0, (name, "is inside out")


def test_both_sides_are_mirror_images(skin):
    def order(points):
        return points[np.lexsort(np.round(points, 5).T)]

    assert {name[2:] for name in skin if name[:2] == "l_"} == {name[2:] for name in skin if name[:2] == "r_"}
    for name, (points, _) in skin.items():
        twin = skin["r_" + name[2:] if name.startswith("l_") else name][0]
        if not name.startswith("r_"):
            np.testing.assert_allclose(order(points * [1, -1, 1]), order(twin), atol=2e-6, err_msg=name)


def station_outline(station):
    _, back, belly, _, middle = station
    levels = np.cos(np.linspace(0, np.pi, 81))
    heights = np.where(levels > 0, middle + levels * (back - middle), middle + levels * (middle - belly))
    side = np.stack([[half_width(station, level) for level in levels], heights], axis=1)
    return ring(np.concatenate([side, side[-2:0:-1] * [-1, 1]]))


def test_tail_trunk_and_neck_follow_their_cuts(skin):
    triangles = corners(skin, "axial_hide")
    for station in STATIONS:
        x, back, belly, half, _ = station
        cut = section(triangles, (x, 0, 0))
        assert cut[:, :, 1].max() == pytest.approx(back, abs=0.006), x
        assert cut[:, :, 1].min() == pytest.approx(belly, abs=0.006), x
        if any(rear < x < front for rear, front in LIMB_ROOTS):
            assert cut[:, :, 0].max() > half - 0.005, x
        else:
            assert_same_cut(cut, station_outline(station), x)


def test_length_from_snout_to_tail_tip(skin, home):
    points, _ = skin["axial_hide"]
    tail = home[1].body("tail_base").xpos + TAIL_DISTAL + TAIL_TIP - [home[1].body("l_thigh").xpos[0], 0, 0]
    assert points[:, 0].min() == pytest.approx(tail[0], abs=0.002)
    assert np.ptp(points[:, 0]) == pytest.approx(7.81, abs=0.01)


def rounded(front, rear, inner, outer):
    """The outline of a cut through a limb, as (outward, forward)."""
    turn = np.linspace(0, 2 * np.pi, 121)[:-1]
    out, ahead = np.cos(turn), np.sin(turn)
    out = np.sign(out) * np.abs(out) ** (2 / LEG_SQUARENESS) * np.where(out > 0, outer, inner)
    ahead = np.sign(ahead) * np.abs(ahead) ** (2 / LEG_SQUARENESS) * np.where(ahead > 0, front, rear)
    return ring(np.stack([out, ahead], axis=1))


def assert_limb(triangles, name, upper, lower, flesh):
    along = lower - upper
    front = unit([-along[2], 0, along[0]])
    axes = unit(along), np.cross(front, unit(along)), front
    for share, *sides in flesh:
        assert_same_cut(section(triangles, upper + share * along, axes), rounded(*sides), (name, share))


def test_legs_follow_their_cuts(skin, home):
    data = home[1]
    joints = np.array([data.body("l_" + name).xpos for name in ("thigh", "shin", "metatarsus", "foot")])
    joints[:, 0] -= joints[0, 0]
    triangles = corners(skin, "l_hindlimb_hide")
    # In a bend a plane square to one bone cuts the next one too. The thigh ends in the flank above, and from 0.75 on
    # the first toe grows out of the metatarsus.
    for i, (name, first, last) in enumerate((("thigh", 0.2, 0.8), ("shank", 0.1, 0.95), ("metatarsus", 0.2, 0.6))):
        flesh = [row for row in LEG_FLESH[name] if first < row[0] < last]
        assert len(flesh) >= 2, name
        assert_limb(triangles, name, joints[i], joints[i + 1], flesh)
    # The thighs bulge most below the hip joints, and the trunk is not wider there.
    widest = np.abs(np.concatenate([skin["axial_hide"][0], skin["l_hindlimb_hide"][0]])[:, 1]).max()
    assert widest == pytest.approx(0.341, abs=OUTLINE)


def test_arms_follow_their_cuts(skin):
    triangles = corners(skin, "l_forelimb_hide")
    for i, name in enumerate(("upper arm", "forearm")):
        assert_limb(triangles, name, ARM[i], ARM[i + 1], ARM_FLESH[i])


def test_limbs_grow_out_of_the_trunk(skin):
    trunk = corners(skin, "axial_hide")
    thigh, arm = skin["l_hindlimb_hide"][0], skin["l_forelimb_hide"][0]
    arm = arm[arm[:, 2] > 1.2]
    for name, root in (("thigh", thigh[thigh[:, 2] > 1.61]), ("upper arm", arm[arm[:, 0] > 1.25])):
        assert len(root) > 10
        for point in root:
            assert crossings(trunk, point, (0.1, 1, 0.2))[1].sum() == 1, (name, point, "shows outside of the trunk")


def test_hands_and_fingers_have_their_size(skin):
    hand = corners(skin, "l_forelimb_hide", *(f"l_finger_{i}" for i in FINGERS))
    wrist, knuckle = ARM[2], np.array([1.213, 0.233, 0.962])
    across = unit(np.cross(knuckle - wrist, (0, 1, 0)))
    flat = unit(np.cross(across, knuckle - wrist))

    def size(place, way):
        return reach(hand, place, way) + reach(hand, place, -way)

    middle = (wrist + knuckle) / 2
    assert (size(middle, across), size(middle, flat)) == pytest.approx(PALM, abs=0.01)
    best, low, high = KNUCKLES
    broad = np.ptp(section(hand, wrist + 0.85 * (knuckle - wrist), (unit(knuckle - wrist), across, flat))[:, :, 0])
    assert low < broad < high and broad == pytest.approx(best, abs=0.01)
    for finger, joints in FINGERS.items():
        tip = np.array(HAND_CLAWS[finger][0])
        for i, (joint, half, high) in enumerate(joints):
            # The knuckles lie in the palm.
            if i == 0:
                continue
            bone = unit(np.subtract(joint, joints[i - 1][0]))
            side = unit(np.cross(bone, tip - joints[-1][0]))
            up = np.cross(bone, side)
            assert size(joint, side) / 2 == pytest.approx(half, abs=0.004), (finger, i)
            assert size(joint, up) / 2 == pytest.approx(high, abs=0.004), (finger, i)


def test_claws_of_the_hand_have_their_place_and_size(skin):
    for finger, (tip, deepest, deep, wide) in HAND_CLAWS.items():
        points, faces = skin[f"l_hand_claw_{finger}"]
        root = np.array(FINGERS[finger][-1][0])
        chord = np.array(tip) - root
        end = points[(points @ chord).argmax()]
        np.testing.assert_allclose(end, tip, atol=0.003, err_msg=str(finger))
        bone = root - FINGERS[finger][-2][0]
        side = unit(np.cross(bone, chord))
        axes = unit(chord), side, np.cross(unit(chord), side)
        sizes = np.array(
            [np.ptp(section(points[faces], root + s * chord, axes), axis=(0, 1)) for s in (0.12, 0.2, 0.5)]
        )
        assert sizes[:, 1].max() == pytest.approx(deepest, abs=0.006), finger
        assert sizes[2] == pytest.approx((wide, deep), abs=0.004), finger
        # The claw hooks downward: its middle lies above the line from joint to tip.
        middle = section(points[faces], root + 0.5 * chord, axes)[:, :, 1].mean()
        assert abs(middle) > 0.08 * np.linalg.norm(chord), finger


def foot(home, skin):
    """All nets of the left foot; x and y count from the base of the middle toe."""
    names = [name for name in skin if name.startswith(("l_hindlimb", "l_digit", "l_ungual", "l_hallux"))]
    base = home[1].body("l_foot").xpos - [home[1].body("l_thigh").xpos[0], 0, 0]
    return {name: corners(skin, name) - [*base[:2], 0] for name in names}


def test_toes_have_their_size(skin, home):
    nets = foot(home, skin)
    for toe, joints in TOES.items():
        flesh = np.concatenate([nets["l_hindlimb_hide"], nets["l_hallux_hide" if toe == 1 else f"l_digit_{toe}"]])
        for i, (joint, half, above) in enumerate(joints):
            ahead, behind = joints[min(i + 1, len(joints) - 1)][0], joints[max(i - 1, 0)][0]
            side = unit(np.cross((0, 0, 1), np.subtract(ahead, behind)))
            wide = reach(flesh, joint, side) + reach(flesh, joint, -side)
            assert wide / 2 == pytest.approx(half, abs=0.006), (toe, i)
            up = np.cross(unit(np.subtract(ahead, behind)), side) if toe == 1 else (0, 0, 1)
            assert reach(flesh, joint, up) == pytest.approx(above, abs=0.006), (toe, i)


def test_claws_of_the_toes_have_their_place_and_size(skin, home):
    nets = foot(home, skin)
    for toe, (tip, length) in TOE_CLAWS.items():
        points = nets["l_hallux_claw" if toe == 1 else f"l_ungual_{toe}"].reshape(-1, 3)
        joint = np.array(TOES[toe][-1][0])
        end = points[(points @ (np.array(tip) - joint)).argmax()]
        np.testing.assert_allclose(end, tip, atol=0.005, err_msg=str(toe))
        assert np.linalg.norm(end - joint) == pytest.approx(length, abs=0.006), toe
    low, high = FIRST_CLAW_CLEARANCE
    assert low < nets["l_hallux_claw"][:, :, 2].min() < high


def test_the_foot_stands_on_its_pads(skin, home):
    nets = foot(home, skin)
    sole = np.concatenate([net for name, net in nets.items() if "hallux" not in name])
    down = (0, 0, -1)
    for name, pads in PADS.items():
        for x, y in pads:
            assert -0.001 < 0.03 - reach(sole, (x, y, 0.03), down) < 0.004, (name, x, y)
        # Between two pads of a toe there is a crease.
        for (x0, y0), (x1, y1) in zip(pads[:-1], pads[1:]):
            across = [(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, 0.03) for s in np.linspace(0.2, 0.8, 13)]
            assert max(0.03 - reach(sole, place, down) for place in across) > 0.0045, (name, x0, x1)
    for x, y in HOLLOWS:
        assert 0.008 < 0.05 - reach(sole, (x, y, 0.05), down) < 0.027
    # The heel leaves a round cushion at the ground, and nothing lies below it.
    cushion = home[0].geom("l_plantar_hide")
    assert -0.001 < home[1].geom_xpos[cushion.id, 2] - cushion.size[2] <= 0
    assert min(points[:, 2].min() for points, _ in skin.values()) > -0.001


def test_head_follows_its_cuts(head):
    for x, (whole, *outline) in HEAD.items():
        cut = section(head, (x, 0, 0))
        off = gaps(np.array(outline, dtype=float), cut)
        assert off.max() < 1000 * OUTLINE, (x, outline[off.argmax()], off.max())
        assert area(cut) / 100 == pytest.approx(whole, rel=AREA), x
        assert cut[:, :, 0].max() == pytest.approx(max(y for y, _ in outline), abs=4), x


def test_two_crests_stand_before_the_eyes(head):
    for x, height in CREST.items():
        assert section(head, (x, 0, 0))[:, :, 1].max() == pytest.approx(height, abs=4), x
    # Its edge leans outward, as in the cuts above.
    for x in (180, 205, 255, 310):
        cut = section(head, (x, 0, 0)).reshape(-1, 2)
        edge = max(HEAD[x][1:], key=lambda point: point[1])[0]
        assert abs(cut[cut[:, 1].argmax(), 0]) == pytest.approx(edge, abs=5), x
    # They are two: the roof between them lies as low as behind them. Forward they run out into the ridge of the nose.
    top = {x: section(head, (x, 0, 0))[:, :, 1].max() for x in range(120, 420, 10)}
    middle = {x: reach(head, (x, 0, 200), (0, 0, 1)) + 200 for x in top}
    assert max(top, key=lambda x: top[x]) in (190, 200, 210)
    assert top[200] - middle[200] == pytest.approx(45, abs=5)
    assert max(middle.values()) < 310
    assert all(-1 < top[x] - top[x + 10] < 9 for x in range(210, 410, 10))


def test_eyes_look_out_of_their_sockets(home, head):
    outward, upward = GAZE
    gaze = np.array([np.cos(outward) * np.cos(upward), np.sin(outward) * np.cos(upward), np.sin(upward)])
    middle, ball, _ = oval(home, "l_eyelid")
    np.testing.assert_allclose(middle, EYE, atol=1)
    np.testing.assert_allclose(2 * ball, EYEBALL, atol=0.5)
    c, s = np.cos(DIP), np.sin(DIP)
    for name, wide in (("l_eye", IRIS), ("l_pupil", PUPIL)):
        place, size, turn = oval(home, name)
        assert 2 * size[0] == pytest.approx(wide, abs=0.5)
        axis = np.array([turn[0, 2] * c - turn[2, 2] * s, turn[1, 2], turn[0, 2] * s + turn[2, 2] * c])
        assert axis @ gaze > np.cos(np.radians(1)), name
        assert unit(place - middle) @ gaze > np.cos(np.radians(1)), name
        # Iris and pupil lie on the ball, not in front of it.
        assert np.linalg.norm(place - middle) + size[2] == pytest.approx(EYEBALL / 2, abs=1.5), name
    # The lids leave an opening over the ball: seen along the gaze no skin lies before it there.
    ahead = unit([gaze[1], -gaze[0], 0])
    up = np.cross(ahead, gaze)
    near = head[np.linalg.norm(head.mean(axis=1) - EYE, axis=1) < 90]
    seen = []
    for a in range(-27, 28):
        for b in range(-27, 28):
            if a * a + b * b < 27**2:
                place = np.array(EYE) + a * ahead + b * up
                if not len(crossings(near, place + np.sqrt(27.5**2 - a * a - b * b) * gaze, gaze)[0]):
                    seen.append((a, b))
    assert np.ptp(seen, axis=0) == pytest.approx(LIDS, abs=4)
    # Pupil and iris show, and the upper lid covers more of the ball than the lower one.
    assert {(0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)} <= set(seen)
    # The brow stands out over the eye.
    assert reach(head, (165, 0, 290), (0, 1, 0)) > EYE[1] + 15


@pytest.mark.parametrize("name, opening, depth", [("naris", NOSTRIL, 6), ("ear", EAR, 6)])
def test_nostrils_and_ears_are_openings(home, head, name, opening, depth):
    (x, y, z), (long, high), lean = opening
    turn = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    a, b = 1.45 * long * np.cos(turn), 1.45 * high * np.sin(turn)
    around = x + a * np.cos(lean) + b * np.sin(lean), z - a * np.sin(lean) + b * np.cos(lean)
    rim = [reach(head, (ahead, 0, up), (0, 1, 0)) for ahead, up in zip(*around)]
    assert np.mean(rim) == pytest.approx(y, abs=4)
    # The skin turns inward there, and at the bottom lies a dark oval.
    assert reach(head, (x, 0, z), (0, 1, 0)) < np.mean(rim) - depth
    middle, half, _ = oval(home, "l_" + name)
    assert middle[[0, 2]] == pytest.approx((x, z), abs=1)
    assert half[0] <= long and half[2] <= high


def test_a_fine_line_parts_the_lips(head):
    def side(x, z):
        return reach(head, (x, 0, z), (0, 1, 0))

    for x, height in MOUTH.items():
        heights = np.arange(height - 14, height + 14.5, 0.5)
        widths = np.array([side(x, z) for z in heights])
        deepest = widths.argmin()
        assert heights[deepest] == pytest.approx(height, abs=3), x
        assert widths[deepest] < min(widths[:8].max(), widths[-8:].max()) - 5, x
        # It is a line, not a gap.
        assert np.count_nonzero(widths < widths[deepest] + 4) <= 8, x
    # Behind the corner of the mouth the cheek is whole.
    widths = np.array([side(225, z) for z in np.arange(20, 80, 1.0)])
    assert np.abs(np.diff(widths, 2)).max() < 1.5


def test_contact_shapes_lie_inside_the_skin(home, skin):
    model, data = home
    nets = [corners(skin, name) for name in skin if not name.startswith("r_")]
    for geom in np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (model.geom_contype > 0)):
        name = model.geom(geom).name
        if name.startswith("r_"):
            continue
        points = np.unique(mesh_points(model, data, geom).round(5), axis=0) - [data.body("l_thigh").xpos[0], 0, 0]
        middle = points.mean(axis=0)
        for point in points[points[:, 1] >= 0]:
            way = point - middle
            size = np.linalg.norm(way)
            inside = any(crossings(net, point - 0.008 * way / size, way / size)[1].sum() > 0 for net in nets)
            assert inside, (name, point)


def test_the_skin_bends_without_tearing(home, skin):
    model, start = home
    data = mujoco.MjData(model)
    edges = {name: np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]) for name, (_, f) in skin.items()}
    for joint in range(model.njnt):
        name = model.joint(joint).name
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE or name.startswith("r_"):
            continue
        for angle in model.jnt_range[joint]:
            data.qpos[:] = start.qpos
            data.qpos[model.jnt_qposadr[joint]] = angle
            mujoco.mj_forward(model, data)
            for part, (points, faces) in surfaces(model, data).items():
                rest = skin[part][0]
                assert volume(points[faces]) == pytest.approx(volume(rest[faces]), rel=0.04), (name, angle, part)
                a, b = edges[part].T
                before = np.linalg.norm(rest[a] - rest[b], axis=1)
                now = np.linalg.norm(points[a] - points[b], axis=1)
                worst = (now / np.maximum(before, 0.04)).argmax()
                assert now[worst] < 2.6 * max(before[worst], 0.04), (name, angle, part, rest[a[worst]])


def test_files_stay_small(folder):
    assert (folder / build_anatomy.MODEL_NAME).stat().st_size < 480_000
    assert (folder / "textures" / "hide.png").stat().st_size < 480_000
