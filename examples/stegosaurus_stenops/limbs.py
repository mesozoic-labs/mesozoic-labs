"""Paired manus/pes and specimen-scaled limb segments, in meters and kilograms."""

from __future__ import annotations

import math
from xml.etree import ElementTree as ET

import numpy as np

# Hip pitch, knee and ankle angles are zero at the built-in standing pose.
LEGS = ("lf", "rf", "lh", "rh")
JOINTS = ("roll", "pitch", "flex", "ankle")
# The free torso rests at this height, and the hip joints stand at this x of the neutral pose. Fossil places are measured
# forward from the hip joints: add HIPS_X to compare them with the numbers of this example. Heights are the same.
ROOT_HEIGHT = 1.20
HIPS_X = -0.62
# Least and greatest inside angle of elbow and knee in degrees. Both ends of the elbow and the bent end of the knee are
# those of the relative Kentrosaurus (Mallison 2010, doi.org/10.1007/s00015-010-0024-2).
INSIDE_ANGLES = {"f": (60, 170), "h": (60, 175)}
# Level cuts through the left legs at rest, from the uppermost one inside the trunk to the sole: height, half length from
# front to back, half width, and how far the middle lies ahead of the line from joint to joint and beside it. Each cut is a
# superellipse of the exponent RING_EXPONENT. The bones are scanned, the flesh round them is an estimate.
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
    (0.150, 0.080, 0.113, -0.002, 0.025),
    (0.100, 0.096, 0.138, 0.017, 0.031),
    (0.050, 0.098, 0.145, 0.045, 0.000),
    (0.000, 0.098, 0.145, 0.045, 0.000),
]
HOOF = ".255 .24 .19 1"
VISUAL = {"contype": "0", "conaffinity": "0", "mass": "0", "group": "2"}
SOLE = {
    "contype": "2",
    "conaffinity": "1",
    "condim": "3",
    "mass": "0",
    "group": "3",
    "rgba": ".28 .26 .2 1",
    "friction": "1 .008 .001",
}


def _vector(values):
    return " ".join(f"{float(v):.7g}" for v in values)


def morphology(leg):
    """Upper joint, lengths of the two segments, height of the wrist or ankle, its x from the upper joint at rest, bend.

    The spacings between the joint centers were measured on the scan of the skeleton. They are shorter than the bones,
    because each joint center lies inside the rounded ends. The places of the joints in the standing pose are estimates.
    The model leaves two things out: its legs bend in upright planes that point forward, but in the skeleton the knee
    stands 41 mm farther out than the hip joint, and hands and feet turned about 20 degrees outward.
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


def flesh_sides(leg, x, z):
    """Inner and outer side (y) of a left leg at rest over a grid of x and z. Both are zero where there is no leg."""
    rings = np.array(FORE_RINGS if leg.endswith("f") else HIND_RINGS)[::-1]
    joint = np.array(morphology(leg)[0])
    upper, lower = segments(leg)
    wrist = joint + upper + lower
    # The line of the joints runs on above the shoulder and straight down below wrist or ankle.
    line = np.array((wrist * (1, 1, 0), wrist, joint + upper, joint - upper))
    level = rings[:, 0]
    middle_x = np.interp(level, line[:, 2], line[:, 0]) + rings[:, 3]
    ring_x, ring_y, length, width = (
        np.interp(z, level, column) for column in (middle_x, joint[1] + rings[:, 4], rings[:, 1], rings[:, 2])
    )
    share = np.minimum(np.abs(x[:, None] - ring_x) / length, 1) ** RING_EXPONENT
    half = width * (1 - share) ** (1 / RING_EXPONENT)
    leg_here = (half > 0) & (z <= level[-1])
    return np.where(leg_here, ring_y - half, 0.0), np.where(leg_here, ring_y + half, 0.0)


def _guard_radius(leg, start, end):
    """Least distance from the line of the joints to the skin between two heights: this capsule stays inside the leg."""
    rings = np.array(FORE_RINGS if leg.endswith("f") else HIND_RINGS)[::-1]
    levels = np.linspace(start, end, 50)
    length, width, ahead, beside = (np.interp(levels, rings[:, 0], column) for column in rings.T[1:])
    return min(np.min(length - abs(ahead)), np.min(width - abs(beside)))


def _outline(leg, vectors, height):
    """Rings follow the joint centres, then flare into a broad, flattened sole."""
    fore = leg.endswith("f")
    upper, lower = vectors
    wrist = upper + lower
    r = 0.105 if fore else 0.176
    s = 0.071 if fore else 0.096
    rings = []
    # Each cross section blends continuously between the adjoining links.
    for t, rx, ry, front, blend in (
        (-0.12, 0.68, 0.78, 0, 0),
        (0.04, 1.06, 0.97, 0.03, 0),
        (0.24, 1.15, 1.0, 0.1, 0),
        (0.50, 1.02, 0.85, 0.035, 0),
        (0.75, 0.81, 0.74, 0, 0.03),
        (0.89, 0.71, 0.65, 0, 0.17),
        (1.0, 0.68, 0.62, 0, 0.48),
    ):
        rings.append((upper * t + [r * front, 0, 0], rx * r, ry * r, (1 - blend, blend, 0), 0))
    for t, rx, ry, blend_upper, blend_foot in (
        (0.12, 1.10, 1.02, 0.13, 0),
        (0.28, 1.14, 1.01, 0.01, 0),
        (0.50, 0.98, 0.94, 0, 0),
        (0.73, 0.84, 0.87, 0, 0.02),
        (0.90, 0.83, 0.85, 0, 0.18),
        (1.0, 0.86, 0.90, 0, 0.49),
    ):
        rings.append((upper + lower * t, rx * s, ry * s, (blend_upper, 1 - blend_upper - blend_foot, blend_foot), 0))
    if fore:
        # Upright metacarpus above a short crescent. The hind edge hollows
        # beneath the centre of the metacarpal arcade.
        foot = (
            (0.82, -0.004, 0.062, 0.069, 0.86, 0),
            (0.63, 0.001, 0.065, 0.077, 1, 0.1),
            (0.45, 0.009, 0.074, 0.09, 1, 0.28),
            (0.31, 0.015, 0.088, 0.11, 1, 0.65),
            (0.21, 0.017, 0.096, 0.125, 1, 0.93),
            (0.12, 0.019, 0.097, 0.127, 1, 1),
            (0.047, 0.020, 0.088, 0.114, 1, 1),
            (0.015, 0.021, 0.077, 0.096, 1, 1),
            (0.008, 0.028, 0.032, 0.068, 1, 1),
        )
    else:
        # Hock transitions into the cushion behind the metatarsus and three
        # short digital lobes at the front of the pes.
        foot = (
            (0.82, -0.016, 0.079, 0.082, 0.86, 0),
            (0.63, -0.017, 0.098, 0.088, 1, 0.08),
            (0.46, -0.002, 0.128, 0.102, 1, 0.27),
            (0.33, 0.010, 0.154, 0.115, 1, 0.58),
            (0.22, 0.016, 0.18, 0.131, 1, 0.92),
            (0.12, 0.015, 0.185, 0.134, 1, 1),
            (0.05, 0.013, 0.17, 0.127, 1, 1),
            (0.016, 0.012, 0.15, 0.11, 1, 1),
            (0.008, 0.032, 0.093, 0.056, 1, 1),
        )
    for h, dx, rx, ry, weight, shape in foot:
        rings.append((wrist + [dx, 0, (h - 1) * height], rx, ry, (0, 1 - weight, weight), shape))
    return rings


def _pad_centres(fore):
    if fore:
        return ((0.012, -0.077), (0.051, 0), (0.012, 0.077))
    return ((-0.082, 0), (0.108, -0.087), (0.133, 0), (0.108, 0.087))


def _plantar_height(x, y, centres):
    # Keep the centre of the cushion flat and roll the unsupported rim up.
    # Positive signed distance is outside a side of the pad support polygon.
    outside = False
    distance = math.inf
    for (a, b), (c, d) in zip(centres, centres[1:] + centres[:1], strict=True):
        dx, dy = c - a, d - b
        outside |= dy * (x - a) > dx * (y - b)
        along = np.clip(((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        distance = min(distance, math.hypot(x - a - along * dx, y - b - along * dy))
    return 0.0018 + (0.14 * distance if outside else 0.0)


def _limb_skin(asset, leg, origin, vectors, height):
    """One weighted surface over the knee, hock/carpus and foot cushions."""
    n = 48
    orig = np.array(origin)
    vertices, faces, uv = [], [], []
    bindings = [[] for _ in range(3)]
    sections = _outline(leg, vectors, height)
    centres = _pad_centres(leg.endswith("f"))
    foot_origin = orig + vectors[0] + vectors[1]
    for j, (center, rx, ry, weights, shape) in enumerate(sections):
        for i in range(n):
            angle = 2 * math.pi * i / n
            x, y = rx * math.cos(angle), ry * math.sin(angle)
            if shape and leg.endswith("f"):
                x += shape * 0.56 * max(-x, 0) * math.exp(-((y / 0.058) ** 2))
                # Metacarpals I–V contribute shallow relief around the front
                # of the hand rather than five long, separate toes.
                x += shape * max(x, 0) * 0.075 * math.cos(2 * math.pi * y / 0.046)
            elif shape and x > 0:
                # Three short digital lobes, a broader toe end and a tapered heel.
                x += shape * max(x, 0) * 0.10 * math.cos(2 * math.pi * y / 0.083)
                y *= 1 + shape * 0.16 * math.cos(angle)
            point = orig + center + (x, y, 0)
            if point[2] < 0.025:
                local_x, local_y = point[:2] - foot_origin[:2]
                surface = _plantar_height(local_x, local_y, centres)
                if leg.endswith("h"):
                    # The loaded heel cushion compresses furthest at touchdown.
                    surface += 0.0025 * np.clip((0.055 - local_x) / 0.095, 0.0, 1.0)
                point[2] = max(point[2], surface)
            vertices.extend(point)
            # Sample the same hide as the adjoining flank. Orient its grain
            # down the limb and around the cushion without a circumferential seam.
            dx, dy, dz = point - orig
            uv.extend(
                (0.50 + 0.067 * (orig[0] + 0.85) + 0.063 * dz + 0.021 * dx, 0.695 + 0.40 * dx + 0.18 * dy - 0.015 * dz)
            )
            k = j * n + i
            for b, w in enumerate(weights):
                if w > 0:
                    bindings[b].append((k, w))
            if j:
                a = (j - 1) * n + i
                b = (j - 1) * n + (i + 1) % n
                faces.extend((a, b + n, b, a, a + n, b + n))
    bottom = (len(sections) - 1) * n
    for i in range(1, n - 1):
        faces.extend((0, i, i + 1, bottom, bottom + i + 1, bottom + i))
    skin = ET.SubElement(
        asset,
        "skin",
        name=leg + "_hide",
        material="hide",
        texcoord=_vector(uv),
        group="2",
        vertex=_vector(vertices),
        face=" ".join(map(str, faces)),
    )
    bind_pos = (orig, orig + vectors[0], orig + vectors[0] + vectors[1])
    for name, pos, bind in zip(("upper", "lower", "foot"), bind_pos, bindings, strict=True):
        indices, weights = zip(*bind, strict=True)
        ET.SubElement(
            skin,
            "bone",
            body=leg + "_" + name,
            bindpos=_vector(pos),
            bindquat="1 0 0 0",
            vertid=" ".join(map(str, indices)),
            vertweight=_vector(weights),
        )


def _nail_mesh(asset, name, length, width, height):
    """Broad ungual with a nearly planar sole and gently beveled keratin crown."""
    # Perimeter at the rear, shoulder and blunt front of the nail.
    yz = (
        (-1, 0.15),
        (-0.85, 0.70),
        (-0.48, 0.95),
        (0, 1),
        (0.48, 0.95),
        (0.85, 0.70),
        (1, 0.15),
        (0.78, 0),
        (0.30, -0.025),
        (-0.30, -0.025),
        (-0.78, 0),
    )
    points = []
    faces = []
    for j, (x, ry, rz) in enumerate(((0, 0.72, 0.65), (0.34, 1, 1), (0.72, 0.97, 0.86), (1, 0.68, 0.48))):
        for i, (y, z) in enumerate(yz):
            points.extend((x * length, y * width * ry, z * height * rz))
            if j:
                a = (j - 1) * len(yz) + i
                b = (j - 1) * len(yz) + (i + 1) % len(yz)
                faces.extend((a, b + len(yz), b, a, a + len(yz), b + len(yz)))
    top = 3 * len(yz)
    for i in range(1, len(yz) - 1):
        faces.extend((0, i, i + 1, top, top + i + 1, top + i))
    ET.SubElement(asset, "mesh", name=name, vertex=_vector(points), face=" ".join(map(str, faces)))


def _inertial(body, part, joint):
    """Mass, center and inertia of one part. Joint is the place of the body in the neutral pose."""
    inertia = part.mass * (np.trace(part.spread) * np.eye(3) - part.spread)
    ET.SubElement(
        body,
        "inertial",
        pos=_vector(part.center - joint),
        mass=f"{part.mass:.7g}",
        fullinertia=_vector((*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2])),
    )


def _sole_pad(body, name, pos, size):
    ET.SubElement(body, "geom", SOLE, type="ellipsoid", name=name, pos=_vector(pos), size=_vector(size))


def _foot(asset, body, leg, height):
    fore = leg.endswith("f")
    name = "manual_nail" if fore else "pedal_hoof"
    if leg.startswith("l"):
        _nail_mesh(asset, name, 0.040 if fore else 0.072, 0.021 if fore else 0.04, 0.030 if fore else 0.054)
    if fore:
        for i, (x, y) in enumerate(_pad_centres(fore)):
            _sole_pad(body, f"{leg}_pad{i}", (x, y, 0.040 - height), (0.061, 0.049, 0.040))
        medial = -1 if leg.startswith("l") else 1
        for i, (x, y) in enumerate(((0.071, medial * 0.080), (0.093, medial * 0.029))):
            ET.SubElement(
                body,
                "geom",
                VISUAL,
                name=f"{leg}_nail{i}",
                type="mesh",
                mesh=name,
                pos=_vector((x, y, 0.014 - height)),
                rgba=HOOF,
            )
    else:
        heel, *digits = _pad_centres(fore)
        _sole_pad(body, leg + "_heel", (*heel, 0.055 - height), (0.095, 0.099, 0.055))
        for i, (x, y) in enumerate(digits):
            _sole_pad(body, f"{leg}_toe{i}", (x, y, 0.046 - height), (0.083, 0.052, 0.046))
            # A short broad nail emerges obliquely from each digital lobe.
            ET.SubElement(
                body,
                "geom",
                VISUAL,
                name=f"{leg}_ungual{i}",
                type="mesh",
                mesh=name,
                pos=_vector((x + 0.019, y, 0.011 - height)),
                euler=_vector((0, 0.035, 0.22 * y / 0.087)),
                rgba=HOOF,
            )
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
        _limb_skin(asset, leg, origin, vectors, height)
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
