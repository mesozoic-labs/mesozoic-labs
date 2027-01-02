"""Paired manus/pes and specimen-scaled limb segments, in meters and kilograms."""

from __future__ import annotations

import math
from xml.etree import ElementTree as ET

import numpy as np

from .axial import HIPS_X, ROOT_HEIGHT, drawn_hide, half_width, read_table, section, slices

# Hip pitch, knee and ankle angles are zero at the built-in standing pose.
LEGS = ("lf", "rf", "lh", "rh")
JOINTS = ("roll", "pitch", "flex", "ankle")
# Least and greatest inside angle of elbow and knee in degrees. Both ends of the elbow and the bent end of the knee are
# those of the relative Kentrosaurus (Mallison 2010, doi.org/10.1007/s00015-010-0024-2). Its knee straightens to 180
# degrees. This one stops at 175, so that the knee does not lock.
INSIDE_ANGLES = {"f": (60, 170), "h": (60, 175)}
# Level cuts through the left legs at rest, from the uppermost one inside the trunk to the sole: height, half length
# from front to back, half width, and how far the middle lies ahead of the line from joint to joint and beside it. Each
# cut is a superellipse of the exponent RING_EXPONENT. The flesh is an estimate round the scanned bones. No hand bone of
# this animal was found, so the lowest cuts of the fore leg are an estimate round the replica hand of the mounted
# skeleton. They were drawn with this hand turned outward. The hand of the model points forward, so its cuts at 0.150
# and 0.100 m are moved by 8 and 22 mm.
RING_EXPONENT = 2.4
HIND_RINGS = [
    (1.380, 0.255, 0.172, -0.007, 0.053),
    (1.300, 0.248, 0.168, -0.004, 0.050),
    (1.200, 0.240, 0.156, -0.001, 0.039),
    (1.100, 0.223, 0.145, 0.001, 0.031),
    (1.020, 0.205, 0.137, 0.003, 0.025),
    (0.940, 0.182, 0.131, 0.004, 0.018),
    (0.860, 0.160, 0.132, 0.005, 0.009),
    (0.790, 0.139, 0.139, 0.003, 0.002),
    (0.720, 0.114, 0.146, -0.015, -0.004),
    (0.660, 0.105, 0.149, -0.020, -0.012),
    (0.600, 0.102, 0.145, -0.023, -0.006),
    (0.530, 0.101, 0.120, -0.020, 0.007),
    (0.460, 0.102, 0.099, -0.011, 0.017),
    (0.400, 0.095, 0.096, -0.009, 0.018),
    (0.330, 0.089, 0.096, -0.007, 0.017),
    (0.270, 0.089, 0.102, -0.006, 0.013),
    (0.220, 0.088, 0.110, -0.003, 0.007),
    (0.170, 0.091, 0.113, -0.006, -0.002),
    (0.120, 0.107, 0.124, -0.008, -0.013),
    (0.070, 0.145, 0.149, 0.005, -0.031),
    (0.030, 0.166, 0.155, 0.007, -0.035),
    (0.000, 0.165, 0.144, 0.005, -0.029),
]
FORE_RINGS = [
    (0.900, 0.169, 0.123, -0.033, 0.033),
    (0.840, 0.165, 0.125, -0.009, 0.035),
    (0.770, 0.172, 0.132, 0.019, 0.042),
    (0.720, 0.188, 0.131, 0.036, 0.047),
    (0.660, 0.199, 0.124, 0.054, 0.043),
    (0.600, 0.168, 0.110, 0.032, 0.020),
    (0.555, 0.120, 0.103, 0.001, 0.002),
    (0.500, 0.119, 0.099, -0.020, -0.008),
    (0.440, 0.110, 0.089, -0.022, -0.004),
    (0.380, 0.101, 0.080, -0.020, -0.001),
    (0.310, 0.085, 0.081, -0.015, 0.000),
    (0.250, 0.077, 0.096, -0.010, 0.002),
    (0.190, 0.076, 0.106, -0.009, 0.013),
    (0.150, 0.080, 0.113, 0.005, 0.021),
    (0.100, 0.096, 0.138, 0.026, 0.011),
    (0.050, 0.098, 0.145, 0.045, 0.000),
    (0.000, 0.098, 0.145, 0.045, 0.000),
]
# The drawn skin of a leg runs out into the flank: between these heights what stands out of the trunk fades away. For
# this the upper arm goes on above the uppermost of FORE_RINGS: height, middle ahead of and beside the shoulder joint,
# half length and half width, from below. The chest narrows to the neck. The front of the arm follows it inward, by up
# to CHEST_SLANT times the half length. No bone gives these numbers: they are chosen, so that the skin shows no step.
FADE = {"f": (0.90, 1.18), "h": (1.00, 1.36)}
SHOULDER = [
    (0.950, -0.018, 0.037, 0.166, 0.123),
    (1.010, -0.045, 0.038, 0.160, 0.120),
    (1.080, -0.078, 0.034, 0.150, 0.112),
    (1.160, -0.105, 0.020, 0.140, 0.100),
]
CHEST_SLANT = 0.60
# Skin round the soles, and the hooves of digits I and II in front and II to IV behind: middle ahead of and beside wrist
# or ankle, the angle by which they point outward (degrees), length, width and height. Only the front of a hoof is bare.
# Which digits had hooves and how large these were are estimates, and their form is chosen. The hind hooves have the
# size of the two hoof bones of this animal that were found, with horn round them. The fore hooves are drawn over a bone
# half way in size between those of two other animals, the young USNM 7401 and the large USNM 4937, because no hand bone
# of this one was found.
SOLES = dict(zip("fh", read_table("sole_outlines.csv")[1].reshape(2, -1, 2), strict=True))
HOOVES = {
    "f": [(0.061, -0.094, -50, 0.068, 0.070, 0.048), (0.104, -0.022, -7, 0.072, 0.072, 0.050)],
    "h": [
        (0.087, -0.135, -10, 0.084, 0.068, 0.050),
        (0.129, -0.031, 0, 0.080, 0.068, 0.048),
        (0.090, 0.080, 15, 0.072, 0.062, 0.044),
    ],
}
# Shape of every hoof from the middle of its bottom to its top: share of the height, rear end and front end in shares of
# the length, and share of the width.
HOOF_RINGS = [
    (0.00, 0.40, 0.55, 0.12),
    (0.00, 0.25, 0.72, 0.48),
    (0.00, 0.10, 0.90, 0.86),
    (0.10, 0.02, 0.97, 0.96),
    (0.32, 0.00, 1.00, 1.00),
    (0.54, 0.00, 0.975, 0.98),
    (0.70, 0.02, 0.91, 0.92),
    (0.84, 0.06, 0.78, 0.80),
    (0.95, 0.14, 0.60, 0.58),
    (1.00, 0.24, 0.42, 0.28),
]
# The hidden cushions that touch the ground: middle ahead of and beside wrist or ankle, and three half axes. Together
# they are as long and wide as the sole: 0.195 by 0.290 m in front and 0.330 by 0.297 m behind.
CUSHIONS = {
    "f": {
        "pad0": (0.0025, -0.090, 0.055, 0.055, 0.040),
        "pad1": (0.0875, 0.000, 0.055, 0.060, 0.040),
        "pad2": (0.0025, 0.090, 0.055, 0.055, 0.040),
    },
    "h": {
        "heel": (-0.0800, -0.0290, 0.080, 0.110, 0.055),
        "toe0": (0.0800, -0.1325, 0.050, 0.045, 0.046),
        "toe1": (0.1150, -0.0290, 0.055, 0.045, 0.046),
        "toe2": (0.0770, 0.0745, 0.050, 0.045, 0.046),
    },
}
HOOF = ".255 .24 .19 1"
VISUAL = {"contype": "0", "conaffinity": "0", "mass": "0", "group": "2"}
# Heights between which each bone of a leg takes over the skin from the one above: trunk to upper arm or thigh, elbow or
# knee, wrist or ankle.
SEAMS = {"f": ((1.13, 0.86), (0.66, 0.50), (0.235, 0.125)), "h": ((1.38, 1.08), (0.82, 0.63), (0.275, 0.145))}
SOLE = {
    "contype": "2",
    "conaffinity": "1",
    "condim": "3",
    "mass": "0",
    "group": "3",
    "rgba": ".28 .26 .2 1",
    "friction": "1 .008 .001",
}


def _vector(values, digits=7):
    return " ".join(f"{float(v):.{digits}g}" for v in values)


def morphology(leg):
    """Upper joint, lengths of the two segments, height of the wrist or ankle, its x from the upper joint at rest, bend.

    The spacings between the joint centers are estimates from the scan of the skeleton, whose wrists are replicas: the
    centers were fitted to the ends of the bones. They are not the lengths of the bones. Hip to knee and shoulder to
    elbow are shorter than femur and humerus, because both centers lie inside the rounded ends. Knee to ankle is a
    little longer than the tibia, which begins below the axis of the knee and reaches past that of the ankle. Elbow to
    wrist is longer than the radius, which lies between the two centers. The places of the joints in the standing pose
    are estimates too. The model leaves two things out, because its legs bend in upright planes that point forward. On
    the scan, set in its standing pose, the knee lies 41 mm farther out than the hip joint. And hands and feet probably
    pointed outward. The evidence chooses 20 degrees for this, after a trackway thought to be of a stegosaur.
    """
    sign = 1 if leg.startswith("l") else -1
    if leg.endswith("f"):
        return (HIPS_X + 1.340, sign * 0.280, 0.842), (0.355, 0.3845), 0.175, -0.150, -1
    return (HIPS_X, sign * 0.259, 1.480), (0.767, 0.520), 0.205, -0.045, 1


def link_angles(x, down, lengths, bend):
    """Absolute proximal and distal inclinations from vertical toward the nose."""
    a, b = lengths
    dist = max(1e-8, math.hypot(x, down))
    cosine = np.clip((dist**2 + a**2 - b**2) / (2 * dist * a), -1, 1)
    proximal = math.atan2(x, down) + bend * math.acos(cosine)
    distal = math.atan2(x - a * math.sin(proximal), down - a * math.cos(proximal))
    return proximal, distal


def resting_angles(leg):
    """The inclinations of link_angles in the standing pose, where the angles of all leg joints are zero."""
    (_, _, z), lengths, height, offset, bend = morphology(leg)
    return link_angles(offset, z - height, lengths, bend)


def segments(leg):
    """Vectors from the upper joint to elbow or knee and from there to wrist or ankle, at rest."""
    lengths = morphology(leg)[1]
    return [
        np.array((math.sin(angle), 0.0, -math.cos(angle))) * length
        for angle, length in zip(resting_angles(leg), lengths, strict=True)
    ]


def cuts(leg):
    """Level cuts through a left leg at rest, upward from the sole.

    Each has its height, x and y of its middle, half its length and half its width.
    """
    level, length, width, ahead, beside = np.array(FORE_RINGS if leg.endswith("f") else HIND_RINGS)[::-1].T
    joint = np.array(morphology(leg)[0])
    upper, lower = segments(leg)
    wrist = joint + upper + lower
    # The line of the joints runs on above the shoulder and straight down below wrist or ankle.
    line = np.array((wrist * (1, 1, 0), wrist, joint + upper, joint - upper))
    return np.column_stack((level, np.interp(level, line[:, 2], line[:, 0]) + ahead, joint[1] + beside, length, width))


def flesh_sides(leg, x, z):
    """Inner and outer side (y) of a left leg at rest over a grid of x and z. Both are zero where there is no leg."""
    level, *columns = cuts(leg).T
    ring_x, ring_y, length, width = (np.interp(z, level, column) for column in columns)
    share = np.minimum(np.abs(x[:, None] - ring_x) / length, 1) ** RING_EXPONENT
    half = width * (1 - share) ** (1 / RING_EXPONENT)
    leg_here = (half > 0) & (z <= level[-1])
    return np.where(leg_here, ring_y - half, 0.0), np.where(leg_here, ring_y + half, 0.0)


def _guard_radius(leg, start, end):
    """Least level distance from the line of the joints to the skin between two heights.

    A capsule stands askew in the leg, so that it still comes up to 4 mm out of the skin.
    """
    rings = np.array(FORE_RINGS if leg.endswith("f") else HIND_RINGS)[::-1]
    levels = np.linspace(start, end, 50)
    length, width, ahead, beside = (np.interp(levels, rings[:, 0], column) for column in rings.T[1:])
    return min(np.min(length - abs(ahead)), np.min(width - abs(beside)))


def _ease(value, start, end):
    """Rises smoothly from 0 at start to 1 at end."""
    share = np.clip((value - start) / (end - start), 0, 1)
    return share * share * (3 - 2 * share)


def _sole_height(leg, x, y):
    """Height of the drawn sole of a left foot: flat between the middles of the cushions, and rising beyond them.

    The cushions sink up to 2.8 mm into the ground, in a walk that starts rolled by 2 degrees. The drawn sole lies as
    far above their lowest points, and its rim rises, so that it stays clear of the ground when the foot rolls over a
    cushion.
    """
    around = np.array([(ahead, beside) for ahead, beside, *_ in CUSHIONS[leg[1]].values()])
    around = around[np.argsort(np.arctan2(*(around - around.mean(axis=0)).T[::-1]))]
    way, point = np.roll(around, -1, axis=0) - around, np.stack((x, y), axis=-1)[:, None] - around
    outside = (way[:, 1] * point[..., 0] > way[:, 0] * point[..., 1]).any(axis=1)
    share = np.clip((point * way).sum(axis=2) / (way**2).sum(axis=1), 0, 1)
    beyond = np.linalg.norm(point - share[..., None] * way, axis=2).min(axis=1)
    return 0.0028 + 0.14 * np.where(outside, beyond, 0)


def _skin_rings(leg):
    """The drawn skin of a left leg at rest: rings of points from the trunk down to the rim of the sole."""
    joint, _, ankle, *_ = morphology(leg)
    table = cuts(leg)
    if leg.endswith("f"):
        table = np.vstack((table, np.array(SHOULDER) + (0, *joint[:2], 0, 0)))
    # The foot needs more rings than the leg above it.
    levels = np.union1d(slices(table, 0, table[-1, 0], 0.002)[1:], (0.012, 0.020, 0.045, 0.060, 0.085, 0.100))[::-1]
    x, y, length, width = np.array([section(table, level) for level in levels]).T[:, :, None]
    # Round cuts turn into the outline of the sole on the way down.
    sole = SOLES[leg[1]]
    round_cut = sole / (np.abs(sole) ** RING_EXPONENT).sum(axis=1)[:, None] ** (1 / RING_EXPONENT)
    share = _ease(levels, 0.9 * ankle, 0.05)[:, None, None]
    ahead, beside = np.moveaxis((1 - share) * round_cut + share * sole, 2, 0)
    y = y + width * beside
    if leg.endswith("f"):
        y -= CHEST_SLANT * _ease(levels, 0.74, 0.92)[:, None] * length * ((1 + ahead) / 2) ** 3
    x = x + length * ahead
    for i, fade in enumerate(_ease(levels, *FADE[leg[1]])):
        if fade:
            out = y[i] - [half_width(section(drawn_hide(), forward), levels[i]) for forward in x[i]]
            # Where nothing is left of the fading part, the skin of the leg lies 12 mm inside the trunk.
            y[i] -= np.maximum(0, fade * (out + 0.012))
    return np.stack((x, y, np.broadcast_to(levels[:, None], x.shape)), axis=2)


def _limb_surface(leg):
    """Closed surface of the drawn skin of one leg at rest."""
    rings = _skin_rings("l" + leg[1])
    level, count = rings[-1, 0, 2], rings.shape[1]
    ankle = morphology("l" + leg[1])[0] + sum(segments(leg))
    # The rim of the sole is round, and two smaller rings and the middle close it.
    middle = cuts("l" + leg[1])[0, [1, 2, 0]]
    sole = np.vstack([middle + share * (rings[-1] * (1, 1, 0) - middle) for share in (1, 0.95, 0.5)] + [middle])
    sole[:, 2] = _sole_height(leg, *(sole - ankle)[:, :2].T)
    sole[:count, 2] += level
    points = np.vstack((*rings[:-1], sole))
    last = len(points) - 1
    start, i = np.meshgrid(np.arange(0, last - count, count), np.arange(count), indexing="ij")
    a, b = (start + i).ravel(), (start + (i + 1) % count).ravel()
    foot = last - count + np.arange(count)
    faces = np.vstack(
        (
            np.column_stack((a, b + count, b)),
            np.column_stack((a, a + count, b + count)),
            [(0, k, k + 1) for k in range(1, count - 1)],
            np.column_stack((np.full(count, last), np.roll(foot, -1), foot)),
        )
    )
    return (points, faces) if leg.startswith("l") else (points * (1, -1, 1), faces[:, ::-1])


def _limb_skin(asset, leg, places):
    """One weighted surface from the trunk over elbow or knee and wrist or ankle to the sole."""
    vertices, faces = _limb_surface(leg)
    # Sample the same hide as the adjoining flank. Orient its grain down the limb and around the cushion without a
    # circumferential seam.
    x, y, z = (vertices - places[0]).T
    along = 0.50 + 0.067 * (places[0][0] + 0.85) + 0.063 * z + 0.021 * x
    uv = np.column_stack((along, 0.695 + 0.40 * x + 0.18 * y - 0.015 * z))
    skin = ET.SubElement(
        asset,
        "skin",
        name=leg + "_hide",
        material="hide",
        texcoord=_vector(np.ravel(uv), 5),
        group="2",
        vertex=_vector(np.ravel(vertices), 5),
        face=" ".join(map(str, np.ravel(faces))),
    )
    # Each bone hands over to the next within a band round the joint. The upper end stays with the trunk.
    past = [_ease(vertices[:, 2], *seam) for seam in SEAMS[leg[1]]]
    weights = {
        leg + "_upper": past[0] - past[1],
        leg + "_lower": past[1] - past[2],
        leg + "_foot": past[2],
        "torso": 1 - past[0],
    }
    for (name, weight), place in zip(weights.items(), (*places, (0, 0, ROOT_HEIGHT)), strict=True):
        indices = np.flatnonzero(weight > 0)
        ET.SubElement(
            skin,
            "bone",
            body=name,
            bindpos=_vector(place),
            bindquat="1 0 0 0",
            vertid=" ".join(map(str, indices)),
            vertweight=_vector(weight[indices], 5),
        )


def _hoof_surface(leg, i):
    """Closed surface of hoof number i of a foot, counted from the inner side.

    Its x and y count from wrist or ankle, z from the ground. It is low and blunt, steep in front, with a round back and
    edge. Its bottom follows the sole and shows below the skin.
    """
    x, y, turn, length, width, height = HOOVES[leg[1]][i]
    count = 18
    angles = 2 * math.pi * np.arange(count) / count
    outline = np.column_stack((np.cos(angles), np.sin(angles)))
    outline /= (np.abs(outline) ** 3).sum(axis=1)[:, None] ** (1 / 3)
    level, rear, front, wide = np.array(HOOF_RINGS).T[..., None]
    along = length * ((rear + front - 1) / 2 + (front - rear) / 2 * outline[:, 0])
    across = width * wide / 2 * outline[:, 1]
    turn = math.radians(turn)
    ahead = x + math.cos(turn) * along - math.sin(turn) * across
    beside = y + math.sin(turn) * along + math.cos(turn) * across
    sole = _sole_height(leg, ahead.ravel(), beside.ravel()).reshape(ahead.shape) - 0.0006
    points = np.stack((ahead, beside, level * height + (1 - level) * sole), axis=2).reshape(-1, 3)
    faces = [(0, k + 1, k) for k in range(1, count - 1)]
    last = len(points) - count
    faces += [(last, last + k, last + k + 1) for k in range(1, count - 1)]
    for start in range(0, last, count):
        for k in range(count):
            n = (k + 1) % count
            faces += [(start + k, start + n, start + count + n), (start + k, start + count + n, start + count + k)]
    faces = np.array(faces)
    return (points, faces) if leg.startswith("l") else (points * (1, -1, 1), faces[:, ::-1])


def _inertial(body, part, joint):
    """Mass, center and inertia of one part. Joint is the place of the body in the neutral pose."""
    inertia = part.mass * (np.trace(part.spread) * np.eye(3) - part.spread)
    ET.SubElement(
        body,
        "inertial",
        pos=_vector(part.center - joint),
        mass=f"{part.mass:.8g}",
        fullinertia=_vector((*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2])),
    )


def _hoof(asset, body, leg, i, height):
    name = f"{leg}_{'nail' if leg.endswith('f') else 'ungual'}{i}"
    points, faces = _hoof_surface(leg, i)
    points[:, 2] -= height
    vertices, triangles = _vector(np.ravel(points), 5), " ".join(map(str, np.ravel(faces)))
    ET.SubElement(asset, "mesh", name=name, smoothnormal="true", vertex=vertices, face=triangles)
    ET.SubElement(body, "geom", VISUAL, name=name, type="mesh", mesh=name, rgba=HOOF)


def _foot(asset, body, leg, height):
    """Hidden cushions and visible hooves."""
    side = 1 if leg.startswith("l") else -1
    for name, (x, y, *size) in CUSHIONS[leg[1]].items():
        place = _vector((x, side * y, size[2] - height))
        ET.SubElement(body, "geom", SOLE, type="ellipsoid", name=f"{leg}_{name}", pos=place, size=_vector(size))
        if name.startswith("toe"):
            _hoof(asset, body, leg, int(name[-1]), height)
    if leg.endswith("f"):
        for i in range(len(HOOVES["f"])):
            _hoof(asset, body, leg, i, height)
    ET.SubElement(body, "site", name=leg + "_sole", pos=_vector((0, 0, -height)), size=".005", group="4")


def add_limbs(torso, actuator, asset, parts):
    """Append the four serial leg chains and torque motors to an MJCF tree. Parts: see masses.body_parts."""
    for leg in LEGS:
        fore = leg.endswith("f")
        origin, _, height, _, bend = morphology(leg)
        vectors = segments(leg)
        places = np.cumsum([origin, *vectors], axis=0)
        upper = ET.SubElement(torso, "body", name=leg + "_upper", pos=_vector(places[0] - (0, 0, ROOT_HEIGHT)))
        lower = ET.SubElement(upper, "body", name=leg + "_lower", pos=_vector(vectors[0]))
        foot = ET.SubElement(lower, "body", name=leg + "_foot", pos=_vector(vectors[1]))
        for i, body in enumerate((upper, lower)):
            a, b = 0.08 * vectors[i], 0.94 * vectors[i]
            ET.SubElement(
                body,
                "geom",
                SOLE,
                name=body.get("name") + "_guard",
                type="capsule",
                fromto=_vector((*a, *b)),
                size=f"{_guard_radius(leg, places[i][2] + a[2], places[i][2] + b[2]):.3f}",
            )
        for body, place in zip((upper, lower, foot), places, strict=True):
            _inertial(body, parts[body.get("name")], place)
        _limb_skin(asset, leg, places)
        _foot(asset, foot, leg, height)
        # Flexion is measured relative to the bent resting limb. Positive motor
        # rotation around +y carries a downward-pointing bone toward the tail.
        proximal, distal = resting_angles(leg)
        rest = 180 - math.degrees(abs(proximal - distal))
        limit = sorted(math.radians(bend * (rest - inside)) for inside in INSIDE_ANGLES[leg[1]])
        rotations = (
            (upper, "roll", "1 0 0", (-0.55, 0.55)),
            (upper, "pitch", "0 1 0", (-0.95, 0.95)),
            (lower, "flex", "0 1 0", limit),
            (foot, "ankle", "0 1 0", (-1.2, 1.2)),
        )
        for body, joint, axis, joint_range in rotations:
            name = f"{leg}_{joint}"
            ET.SubElement(
                body,
                "joint",
                name=name,
                type="hinge",
                axis=axis,
                range=_vector(joint_range),
                damping="9",
                armature=".3",
            )
            max_torque = 1800 if fore else 4200
            ET.SubElement(
                actuator,
                "motor",
                name=name,
                joint=name,
                ctrllimited="true",
                ctrlrange=_vector((-max_torque, max_torque)),
            )
