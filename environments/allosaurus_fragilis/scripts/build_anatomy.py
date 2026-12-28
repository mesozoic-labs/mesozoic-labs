"""Rebuild the anatomical MJCF and its PNG hide texture in SI units.

Run `python environments/allosaurus_fragilis/scripts/build_anatomy.py` from
the repository root. Asset generation uses the Python standard library.

The places of the joints and the cuts of the flesh stand in proportions.py.
Skin and contact shapes are both made from them. This file adds masses,
servos, springs and the choice of the contact shapes.
"""

from math import copysign, cos, hypot, pi, sin
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

if TYPE_CHECKING or __package__:
    from . import proportions as size
    from .surface import add_surface
else:  # Allow a direct, standard-library-only invocation.
    import proportions as size
    from surface import add_surface

ASSETS = Path(__file__).resolve().parents[1] / "anatomical" / "assets"
MODEL_NAME = "allosaurus_fragilis_anatomical.xml"

# Mass in kg, center of mass from the origin of the body in meters, and moments
# of inertia in kg.m2 about axes parallel to those of the body.  Paired parts
# are those of the left side.  All of them are estimates from the volume of the
# flesh: at 1060 kg/m3 for hips, tail and legs, 990 for the head, 930 for the
# neck, and 740 for chest and belly, where lungs and air sacs lie.  The trunk
# carries the mass of the arms.  The centers of thigh, shank and metatarsus lie
# 41, 39 and 48 percent of the way from the upper to the lower joint.  Inertias
# are explicit so that neither skin nor contact shapes can change the masses.
MASSES = {
    "pelvis": (508.6, (0.5836, 0.0, -0.1175), (45.2057, 154.473, 128.926)),
    "neck": (85.4, (0.3365, 0.0, 0.1018), (3.007, 6.1207, 4.2389)),
    "head": (42.4, (0.2103, 0.0, -0.096), (0.6856, 1.6242, 1.2793)),
    "tail_base": (259.6, (-0.5832, 0.0, -0.14), (10.1696, 54.786, 48.5668)),
    "tail_distal": (96.8, (-0.8267, 0.0, -0.055), (0.8793, 46.4982, 46.1475)),
    "thigh": (78.9, (0.0967, 0.0543, -0.252), (2.7227, 3.7218, 1.985)),
    "shin": (27.5, (-0.1534, 0.0037, -0.2445), (1.0064, 1.2043, 0.3363)),
    "metatarsus": (7.5, (0.0289, 0.0025, -0.1739), (0.1063, 0.1043, 0.032)),
    "foot": (4.1, (0.0901, -0.0108, -0.024), (0.0314, 0.0397, 0.0639)),
}

# Every leg servo saturates at its torque limit after this much position
# error: kp = limit / SERVO_SATURATION_RAD.  A 1229 kg animal whose center of
# mass stands 1.56 m high tips over on a stiffness of about mgh = 19 kN.m/rad,
# so a softer servo lets the zero-action statue fall; see
# configs/plant_versions.toml note 28.
SERVO_SATURATION_RAD = 0.1
# The joints of a leg from the hip down: body that turns, axis, range of the
# left leg in radians from the home pose, damping, armature, torque limit in
# N.m.  Pitch is about +Y on both sides and moves the lower end backward.  Roll
# is about +X and moves the left leg outward, so the right leg has the mirrored
# range.  Bones and flesh set three of the ends: 0.20 inward, where the thigh
# meets the foot of the pubis; 0.57 at the ankle, 175 degrees between shank and
# metatarsus; and 0.46 up at the toes, 75 degrees between them and the
# metatarsus.  The other ends lie inside what the joints allow.  An action of 1
# reaches the end of a range, so a wide range makes every random action large:
# the toes end at 1.10 down, 164 degrees, because a walk needs no more.  At
# 1.44 symmetric noise pressed the toes down on average and tipped the statue
# over backward.
LEG_JOINTS = {
    "hip_roll": ("thigh", "1 0 0", (-0.20, 0.42), 110, 2.4, 6700),
    "hip_pitch": ("thigh", "0 1 0", (-0.76, 0.76), 100, 3.5, 8800),
    "knee": ("shin", "0 1 0", (-0.55, 1.08), 80, 2.5, 7800),
    "ankle": ("metatarsus", "0 1 0", (-1.10, 0.57), 48, 1.3, 6000),
    "mtp": ("foot", "0 1 0", (-0.46, 1.10), 18, 0.48, 2800),
}
# The torque in N.m with which each of these joints holds the left leg at home,
# and the damping kv of its servo.  solve_preloads.py computes both from the
# built model: run it with --write after any change of a mass, a length, the
# stance, a foot or a gain.
LEG_HOLD = (-521.93, 381.47, -1038.14, 876.16, 447.66)
LEG_KV = (3970, 4660, 2270, 756, 249)

# Contact shapes.  Each is one convex piece with RING_POINTS points on every
# cut of the flesh that it covers, and MuJoCo builds the hull of its points.
# A terrain task tests every piece in every step, so there are only as many as
# it takes to keep each part of the body as heavy as flesh for its size: a
# thinner shape would need more than 1150 kg/m3.  Trunk, neck and tail: name,
# body, the two ends in meters ahead of the hip joints, and how far the piece
# keeps inside the skin.  Thin parts lose more of their volume to that
# distance, so theirs is smaller.
RING_POINTS = 16
BODY_PIECES = (
    ("pelvic_collision", "pelvis", -0.29, 1.24, 0.0025),
    ("thorax_collision", "pelvis", 1.24, 1.497, 0.0025),
    ("neck_collision", "neck", 1.497, 2.13, 0.0015),
    ("tail_collision", "tail_base", -1.1, -0.29, 0.0015),
    ("tail_collision_2", "tail_base", -1.787, -1.1, 0.0015),
    ("tail_distal_collision", "tail_distal", -2.95, -1.787, 0.0015),
    ("tail_distal_collision_2", "tail_distal", -4.88, -2.95, 0.0015),
)
# The leg: name, body, segment in LEG_FLESH, the two ends as shares of the way
# from the upper to the lower joint, distance from the skin.
LEG_PIECES = (
    ("thigh_collision", "thigh", "thigh", 0.0, 1.0, 0.0025),
    ("shin_collision", "shin", "shank", 0.0, 0.7, 0.0015),
    ("shin_collision_2", "shin", "shank", 0.7, 1.0, 0.0015),
    ("mt_collision", "metatarsus", "metatarsus", 0.0, 0.6, 0.001),
    ("mt_collision_2", "metatarsus", "metatarsus", 0.6, 1.0, 0.001),
)
# The head from the last cut of the neck to the lips, in the frame of the head:
# the place of a cut, then points of its left side from the throat up, outward
# and up.  They span about the largest convex shape that fits into the flesh of
# the head.  The crests, the jaw muscles behind the eyes and the front of the
# jaws reach out of it.
HEAD_CUTS = (
    (-0.115, ((0.028, -0.256), (0.112, -0.2), (0.132, -0.071), (0.087, 0.113))),
    (0.05, ((0.117, -0.269), (0.125, -0.214), (0.113, -0.084), (0.08, 0.101))),
    (0.22, ((0.053, -0.283), (0.095, -0.227), (0.094, -0.097), (0.061, 0.088))),
    (0.42, ((0.024, -0.248), (0.063, -0.2), (0.067, -0.087), (0.038, 0.073))),
    (0.58, ((0.0, -0.22), (0.037, -0.186), (0.038, -0.107), (0.007, 0.006))),
    (0.63, ((0.009, -0.187), (0.011, -0.172), (0.015, -0.136), (0.003, -0.085))),
)


def vec(values):
    return " ".join(f"{value + 0.0:.6g}" for value in values)


def mirror(v, side):
    return v[0], v[1] * side, v[2]


def add(a, b):
    return tuple(m + n for m, n in zip(a, b))


def body(parent, name, pos, part=None, side=1):
    mass, center, inertia = MASSES[part or name]
    node = ET.SubElement(parent, "body", name=name, pos=vec(mirror(pos, side)))
    ET.SubElement(node, "inertial", mass=str(mass), pos=vec(mirror(center, side)), diaginertia=vec(inertia))
    return node


def around(count):
    """Unit vectors all around a cut, the same on its left and right."""
    angles = [2 * pi * (k + 0.5) / count for k in range(count)]
    return [(cos(angle), sin(angle)) for angle in angles]


def body_cut(x, count):
    """The skin at x: its widest height, and points from there, outward and up."""
    row = size.station(x)
    _, back, belly, _, widest = row
    points = []
    for outward, up in around(count):
        share = copysign(abs(up) ** (2 / size.SQUARENESS), up)
        height = share * (back - widest if up > 0 else widest - belly)
        points.append((copysign(size.half_width(row, share), outward), height))
    return (0.0, widest), points


def leg_cut(segment, share, count):
    """The skin square to the line between two joints: points from that line, forward and outward."""
    rows = size.LEG_FLESH[segment]
    above, below = next(pair for pair in zip(rows, rows[1:]) if share <= pair[1][0])
    part = (share - above[0]) / (below[0] - above[0])
    front, rear, inner, outer = (a + (b - a) * part for a, b in zip(above[1:], below[1:]))
    points = []
    for direction in around(count):
        forward, outward = (copysign(abs(v) ** (2 / size.LEG_SQUARENESS), v) for v in direction)
        points.append((forward * (front if forward > 0 else rear), outward * (outer if outward > 0 else inner)))
    return (0.0, 0.0), points


def without_hollows(places, reach):
    """The largest line at or below `reach` that nowhere bends inward.

    Such a line shares one stretch between two places with `reach`. From there
    it runs on straight to both ends, or along `reach` where that is lower.
    """
    lines = []
    for start in range(len(places) - 1):
        line = list(reach)
        for rest, step in ((range(start + 2, len(places)), 1), (range(start - 1, -1, -1), -1)):
            for i in rest:
                near, far = i - step, i - 2 * step
                slope = (line[near] - line[far]) / (places[near] - places[far])
                line[i] = min(line[i], line[near] + slope * (places[i] - places[near]))
        area = sum((line[i] + line[i + 1]) * (places[i + 1] - places[i]) for i in range(len(places) - 1))
        lines.append((area, line))
    return max(lines)[1]


def convex_rings(places, cut, inset):
    """One ring of points at each place, for a convex piece that stays `inset` inside the skin.

    Where the outline is hollow, the straight edges between the cuts themselves
    would leave the flesh. So in each of 96 directions the reach of the skin
    becomes a line along the piece without hollows, and every point moves
    toward the middle of its cut until it lies behind all of these lines.
    """
    directions = around(96)
    skin = [cut(place, len(directions)) for place in places]
    lines = []
    for u, v in directions:
        reach = [max(u * (a + p) + v * (b + q) for a, b in points) - inset for (p, q), points in skin]
        lines.append(without_hollows(places, reach))
    rings = []
    for i, place in enumerate(places):
        (p, q), points = cut(place, RING_POINTS)
        limits = [(u, v, line[i] - u * p - v * q) for (u, v), line in zip(directions, lines)]
        ring = []
        for a, b in points:
            scale = min(1.0, *(limit / (u * a + v * b) for u, v, limit in limits if u * a + v * b > 0))
            ring.append((p + scale * a, q + scale * b))
        rings.append(ring)
    return rings


def body_piece(start, end, inset, origin):
    """The points of a piece of trunk, neck or tail, from the origin of its body."""
    places = [start, *(row[0] for row in size.STATIONS if start < row[0] < end), end]
    left = [
        (x - origin[0], y, z - origin[2])
        for x, ring in zip(places, convex_rings(places, body_cut, inset))
        for y, z in ring
        if y > 0
    ]
    return left + [mirror(point, -1) for point in left]


def leg_piece(segment, vector, start, end, inset):
    """The points of a piece of the left leg, from the joint above it."""
    shares = [start, *(row[0] for row in size.LEG_FLESH[segment] if start < row[0] < end), end]
    length = hypot(*vector)
    x, y, z = (value / length for value in vector)
    level = hypot(x, z)
    forward = (-z / level, 0.0, x / level)
    outward = (-x * y / level, level, -y * z / level)
    rings = convex_rings(shares, lambda share, count: leg_cut(segment, share, count), inset)
    return [
        tuple(share * v + a * f + b * o for v, f, o in zip(vector, forward, outward))
        for share, ring in zip(shares, rings)
        for a, b in ring
    ]


def contact_piece(asset, node, name, points):
    ET.SubElement(asset, "mesh", name=name, vertex=vec(round(value, 4) for point in points for value in point))
    ET.SubElement(node, "geom", name=name, type="mesh", mesh=name, **{"class": "collision"})


def make_legs(pelvis, asset, actuator, sensors, bodies):
    # Each body of the left leg hangs at this place of the one above it.
    places = {
        "thigh": (0.0, size.HIP_HALF_WIDTH, 0.0),
        "shin": size.FEMUR,
        "metatarsus": size.TIBIA,
        "foot": size.METATARSUS,
    }
    vectors = {"thigh": size.FEMUR, "shank": size.TIBIA, "metatarsus": size.METATARSUS}
    # How far the ground lies below the base of the toes at home.
    ground = size.HIP_Z + size.FEMUR[2] + size.TIBIA[2] + size.METATARSUS[2]
    pieces = [
        (name, part, leg_piece(segment, vectors[segment], start, end, inset))
        for name, part, segment, start, end, inset in LEG_PIECES
    ]
    for prefix, side in (("l", 1), ("r", -1)):
        leg, parent = {}, pelvis
        for part, place in places.items():
            parent = leg[part] = bodies[f"{prefix}_{part}"] = body(parent, f"{prefix}_{part}", place, part, side)
        for (joint, (part, axis, span, damping, armature, limit)), kv in zip(LEG_JOINTS.items(), LEG_KV):
            full = f"{prefix}_{joint}"
            if joint == "hip_roll" and side < 0:
                span = (-span[1], -span[0])
            ET.SubElement(
                leg[part],
                "joint",
                name=full,
                type="hinge",
                axis=axis,
                range=vec(span),
                damping=str(damping),
                armature=str(armature),
            )
            ET.SubElement(
                actuator,
                "position",
                name=full,
                joint=full,
                kp=vec((limit / SERVO_SATURATION_RAD,)),
                kv=str(kv),
                ctrlrange=vec(span),
                forcerange=vec((-limit, limit)),
            )
        for name, part, points in pieces:
            contact_piece(asset, leg[part], f"{prefix}_{name}", [mirror(point, side) for point in points])
        # The pad under the base of digit IV and the undersides of digits II,
        # III and IV all touch the floor. The first toe hangs free of it.
        # The pads collide with the ground, never with another part of the animal.
        center, half_axes = size.HEEL_PAD
        ET.SubElement(
            leg["foot"],
            "geom",
            name=f"{prefix}_pad",
            type="ellipsoid",
            pos=vec(mirror(center, side)),
            size=vec(half_axes),
            **{"class": "pad"},
        )
        for digit, (start, end, radius) in size.TOES.items():
            z = radius - size.SOLE
            ET.SubElement(
                leg["foot"],
                "geom",
                name=f"{prefix}_pad_d{digit}",
                type="capsule",
                fromto=vec((*mirror((*start, z), side), *mirror((*end, z), side))),
                size=vec((radius,)),
                **{"class": "pad"},
            )
            ET.SubElement(
                leg["foot"],
                "site",
                name=f"{prefix}_toe_d{digit}",
                pos=vec(mirror((*end, -size.SOLE), side)),
                size=".004",
                group="4",
            )
        ET.SubElement(
            leg["metatarsus"],
            "site",
            name=f"{prefix}_hallux",
            pos=vec(mirror(size.FIRST_TOE_TIP, side)),
            size=".004",
            group="4",
        )
        # The touch sensor counts the contacts inside this box, so it reaches
        # around the pad and all three toes. Its center lies on the ground at
        # home, because the scripted walk plans the steps of this point.
        ET.SubElement(
            leg["foot"],
            "site",
            name=f"{prefix}_foot",
            pos=vec((0.095, 0, -ground)),
            size=".245 .18 .085",
            type="box",
            group="4",
            rgba="0 0 0 0",
        )
    for prefix in ("r", "l"):
        ET.SubElement(sensors, "touch", name=f"{prefix}_foot_touch", site=f"{prefix}_foot")


def make_model():
    root = ET.Element("mujoco", model="allosaurus_fragilis_anatomical")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=".002", gravity="0 0 -9.81", integrator="implicitfast", cone="elliptic")
    ET.SubElement(root, "statistic", center="-.79 0 1.11", extent="4.78")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction="1.10 .006 .0005", condim="3", solref=".012 1", solimp=".92 .99 .002")
    for name, attrs in [
        ("collision", dict(contype="2", conaffinity="1", group="3", rgba=".7 .3 .1 1")),
        ("pad", dict(contype="2", conaffinity="1", group="3", rgba=".6 .2 .1 1")),
        ("hide", dict(contype="0", conaffinity="0", group="1", mass="0")),
    ]:
        ET.SubElement(ET.SubElement(default, "default", {"class": name}), "geom", **attrs)
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", azimuth="93", elevation="-7", offwidth="1280", offheight="800")
    ET.SubElement(visual, "headlight", ambient=".34 .34 .34", diffuse=".40 .40 .40", specular=".07 .07 .07")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".69 .75 .75",
        rgb2=".85 .86 .79",
        width="128",
        height="768",
    )
    ET.SubElement(
        asset,
        "texture",
        name="ground_texture",
        type="2d",
        builtin="checker",
        width="64",
        height="64",
        rgb1=".44 .46 .41",
        rgb2=".48 .50 .45",
    )
    ET.SubElement(
        asset,
        "material",
        name="ground_mat",
        texture="ground_texture",
        texuniform="true",
        texrepeat="1 1",
        specular=".08",
        shininess=".08",
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        name="sun",
        directional="true",
        pos="-2 -4 6",
        dir=".34 .45 -.84",
        diffuse=".80 .73 .62",
        specular=".18 .16 .12",
    )
    ET.SubElement(
        world,
        "light",
        name="skyfill",
        directional="true",
        pos="2 5 5",
        dir="-.3 -.5 -.75",
        diffuse=".32 .38 .42",
        castshadow="false",
    )
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="0 0 .1", material="ground_mat", contype="1", conaffinity="2"
    )
    # The scene has no mocap body: the walking course is measured from the
    # spawn along its heading (base_env.py), not toward a placed target.
    pelvis = body(world, "pelvis", (0, 0, size.HIP_Z))
    ET.SubElement(pelvis, "freejoint", name="root")
    ET.SubElement(pelvis, "site", name="imu", size=".012", group="4")
    neck = body(pelvis, "neck", size.NECK)
    head = body(neck, "head", size.HEAD)
    ET.SubElement(head, "site", name="head_tip", pos=vec(size.HEAD_TIP), size=".01", group="4")
    tail = body(pelvis, "tail_base", size.TAIL_BASE)
    # The springs of the tail swing it as fast as those of the first body did:
    # stiffness and damping grew with the inertia behind each joint.
    ET.SubElement(
        tail,
        "joint",
        name="tail_base_yaw",
        axis="0 0 1",
        range="-.16 .16",
        stiffness="10900",
        damping="555",
        armature="4",
    )
    tip = body(tail, "tail_distal", size.TAIL_DISTAL)
    ET.SubElement(
        tip,
        "joint",
        name="tail_distal_yaw",
        axis="0 0 1",
        range="-.25 .25",
        stiffness="3630",
        damping="254",
        armature="1.1",
    )
    ET.SubElement(tip, "site", name="tail_tip", pos=vec(size.TAIL_TIP), size=".012", group="4")
    bodies = {b.get("name"): b for b in (pelvis, neck, head, tail, tip)}
    # Where the origins of these bodies lie, for pieces counted from the hips and the ground.
    hips = (0.0, 0.0, size.HIP_Z)
    origins = {"pelvis": hips, "neck": add(hips, size.NECK), "tail_base": add(hips, size.TAIL_BASE)}
    origins["tail_distal"] = add(origins["tail_base"], size.TAIL_DISTAL)
    for name, part, start, end, inset in BODY_PIECES:
        contact_piece(asset, bodies[part], name, body_piece(start, end, inset, origins[part]))
    contact_piece(
        asset, head, "head_collision", [(x, y * side, z) for x, cut in HEAD_CUTS for y, z in cut for side in (1, -1)]
    )
    actuators = ET.SubElement(root, "actuator")
    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "gyro", name="pelvis_gyro", site="imu")
    ET.SubElement(sensors, "accelerometer", name="pelvis_accel", site="imu")
    ET.SubElement(sensors, "framequat", name="pelvis_orientation", objtype="site", objname="imu")
    make_legs(pelvis, asset, actuators, sensors, bodies)
    # Gravity preload: each servo's home target sits hold / kp past the home
    # pose, so action zero commands the holding torque at the keyframe.
    left = [hold * SERVO_SATURATION_RAD / joint[-1] for hold, joint in zip(LEG_HOLD, LEG_JOINTS.values())]
    ET.SubElement(
        ET.SubElement(root, "keyframe"),
        "key",
        name="home",
        qpos=vec([0, 0, size.HIP_Z, 1, 0, 0, 0] + [0] * 12),
        ctrl=vec((*left, -left[0], *left[1:])),
    )
    return root, asset, bodies


def write(assets: Path = ASSETS):
    root, asset, bodies = make_model()
    add_surface(asset, bodies, assets)
    ET.indent(root)
    (assets / MODEL_NAME).write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


if __name__ == "__main__":
    write()
