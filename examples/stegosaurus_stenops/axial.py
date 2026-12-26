"""Axial anatomy of the Stegosaurus reference animal, in meters and kilograms.

The tables describe one real skeleton, NHMUK PV R36730, in the neutral pose of the model: x points to the beak. Its bones
were measured and scanned by Maidment, Brassey and Barrett 2015 (doi.org/10.1371/journal.pone.0138352). The flesh round
them and the standing pose are estimates; how high the head and the end of the tail are held is chosen.
Surface meshes follow the tables. Simpler internal shapes follow the same tables, carry the inertia and detect contact
with the ground. The neck and tail respond to the walk through damped, sprung joints.
"""

from math import asin, atan, copysign, cos, exp, pi, radians, sin, sqrt
from xml.etree.ElementTree import Element, SubElement

import numpy as np

from .limbs import ROOT_HEIGHT

# Cross-sections: x, greatest half width, lowest and highest point, height of the widest place, and the exponents of the
# halves of two superellipses that meet at the widest place, below and above it. The last three give the back its roof
# and the hips the shelf of the hip blades, whose front corners make the animal widest half a meter ahead of the hip joints.
TAIL = [
    (-3.505, 0.006, 1.520, 1.538, 1.529, 1.98, 1.98),
    (-3.450, 0.020, 1.507, 1.549, 1.529, 1.99, 1.98),
    (-3.220, 0.036, 1.474, 1.594, 1.532, 2.31, 2.24),
    (-3.020, 0.048, 1.456, 1.640, 1.548, 2.38, 2.18),
    (-2.820, 0.058, 1.441, 1.688, 1.560, 2.37, 2.38),
    (-2.620, 0.068, 1.428, 1.734, 1.569, 2.35, 2.40),
    (-2.420, 0.082, 1.413, 1.772, 1.579, 2.36, 2.57),
    (-2.220, 0.098, 1.405, 1.796, 1.593, 2.35, 2.31),
    (-2.020, 0.115, 1.396, 1.812, 1.588, 2.20, 2.07),
    (-1.820, 0.135, 1.386, 1.836, 1.585, 2.10, 1.78),
    (-1.620, 0.159, 1.368, 1.860, 1.575, 1.98, 1.80),
    (-1.420, 0.191, 1.338, 1.886, 1.559, 1.95, 1.71),
    (-1.220, 0.238, 1.288, 1.892, 1.543, 1.95, 1.62),
    (-1.070, 0.300, 1.215, 1.888, 1.499, 2.04, 1.27),
]
TRUNK = [
    (-0.940, 0.415, 1.115, 1.892, 1.504, 1.97, 1.20),
    (-0.820, 0.502, 1.055, 1.895, 1.475, 1.86, 1.21),
    (-0.700, 0.532, 1.010, 1.890, 1.484, 2.35, 1.21),
    (-0.570, 0.512, 0.965, 1.852, 1.478, 2.41, 1.43),
    (-0.420, 0.478, 0.905, 1.828, 1.456, 3.05, 1.66),
    (-0.300, 0.570, 0.862, 1.814, 1.525, 2.51, 1.34),
    (-0.200, 0.645, 0.832, 1.807, 1.490, 2.01, 1.36),
    (-0.120, 0.661, 0.812, 1.799, 1.491, 1.92, 1.37),
    (-0.050, 0.585, 0.796, 1.791, 1.410, 2.37, 1.53),
    (0.040, 0.523, 0.778, 1.777, 1.278, 2.62, 1.90),
    (0.180, 0.508, 0.752, 1.744, 1.170, 2.08, 1.94),
    (0.330, 0.488, 0.728, 1.706, 1.141, 2.11, 1.94),
    (0.400, 0.478, 0.719, 1.678, 1.120, 2.09, 2.07),
    (0.480, 0.466, 0.708, 1.646, 1.095, 2.06, 2.43),
    (0.560, 0.449, 0.702, 1.605, 1.097, 2.10, 2.57),
    (0.630, 0.434, 0.696, 1.570, 1.087, 2.11, 2.25),
    (0.760, 0.386, 0.700, 1.480, 1.045, 3.05, 2.00),
]
NECK = [
    (0.880, 0.310, 0.730, 1.392, 1.042, 3.25, 1.89),
    (0.980, 0.242, 0.786, 1.306, 1.036, 2.07, 1.91),
    (1.100, 0.190, 0.840, 1.232, 1.044, 2.11, 1.96),
    (1.240, 0.158, 0.884, 1.200, 1.048, 2.10, 1.97),
    (1.380, 0.135, 0.928, 1.218, 1.073, 2.08, 2.00),
    (1.530, 0.118, 0.984, 1.262, 1.123, 2.08, 2.00),
    (1.680, 0.106, 1.050, 1.306, 1.178, 2.10, 1.97),
    (1.800, 0.098, 1.092, 1.338, 1.215, 2.11, 1.96),
]
# Upper part of the head down to the upper jaw, and the lower jaw below it with the mouth closed: x, greatest half width,
# lowest and highest point. These sections are boxier: superellipses of HEAD_EXPONENT about the middle height. The skull
# with its beak is 0.375 m long and hangs 20 degrees beak down.
HEAD_EXPONENT = 3.2
SKULL = [
    (1.850, 0.092, 1.219, 1.312),
    (1.880, 0.092, 1.134, 1.312),
    (1.910, 0.090, 1.146, 1.295),
    (1.940, 0.087, 1.141, 1.277),
    (1.980, 0.078, 1.141, 1.258),
    (2.020, 0.068, 1.134, 1.234),
    (2.060, 0.056, 1.112, 1.207),
    (2.100, 0.049, 1.095, 1.186),
    (2.130, 0.044, 1.093, 1.166),
    (2.160, 0.036, 1.084, 1.138),
    (2.180, 0.025, 1.084, 1.114),
    (2.192, 0.015, 1.080, 1.096),
]
DENTARY = [
    (1.841, 0.062, 1.122, 1.137),
    (1.870, 0.063, 1.109, 1.143),
    (1.900, 0.066, 1.104, 1.165),
    (1.940, 0.061, 1.096, 1.173),
    (1.980, 0.054, 1.093, 1.170),
    (2.020, 0.050, 1.092, 1.167),
    (2.060, 0.041, 1.083, 1.145),
    (2.100, 0.036, 1.075, 1.128),
    (2.130, 0.030, 1.063, 1.115),
    (2.155, 0.030, 1.060, 1.100),
    (2.170, 0.022, 1.067, 1.085),
]
# The skull meets the neck at the first of these x. Horn covers the upper beak ahead of the second.
HEAD = 1.863
BEAK = 2.130
SNOUT = (2.195, 0.0, 1.085)
TAIL_TIP = (-3.505, 0.0, 1.529)
# Each joint of neck and tail lies midway between the centers of two vertebrae in the standing pose: the last of the neck
# and the first of the back, and tail vertebrae 5 and 6, 14 and 15, 24 and 25, 32 and 33. The mounted skeleton has
# replicas of tail vertebrae 4 to 19.
NECK_JOINT = (0.835, 0.0, 1.168)
TAIL_JOINTS = [(-1.110, 0.0, 1.582), (-1.759, 0.0, 1.615), (-2.469, 0.0, 1.590), (-2.899, 0.0, 1.572)]
# 18 plates were found. Number 14 is chosen: it fills a gap in the row that the describers of the skeleton see and another
# study does not. Each plate belongs to the body that carries the vertebra below it. The middle of its lower edge, how far
# that edge rises to the front and how far the blade leans outward (degrees), length and height of the bone, and liters of
# the part outside the skin with its horn. The bones were measured; places and volumes are estimates, sides, lean and horn
# are chosen.
PLATES = [
    ("neck", (1.779, -0.012, 1.297), 14.4, 5, 0.045, 0.099, 0.034),
    ("neck", (1.731, 0.012, 1.280), 16.7, 5, 0.048, 0.109, 0.048),
    ("neck", (1.679, -0.014, 1.266), 17.1, 5, 0.054, 0.109, 0.050),
    ("neck", (1.622, 0.013, 1.247), 17.2, 6, 0.057, 0.121, 0.058),
    ("neck", (1.538, -0.020, 1.226), 16.3, 8, 0.162, 0.118, 0.220),
    ("neck", (1.414, 0.019, 1.191), 13.2, 15, 0.185, 0.125, 0.248),
    ("neck", (1.262, -0.017, 1.150), 3.9, 14, 0.199, 0.262, 0.539),
    ("neck", (1.084, 0.018, 1.167), -15.9, 13, 0.283, 0.353, 1.248),
    ("torso", (0.859, -0.010, 1.302), -35.3, 14, 0.376, 0.461, 2.079),
    ("torso", (0.541, 0.012, 1.516), -24.4, 13, 0.473, 0.496, 3.582),
    ("torso", (0.110, -0.012, 1.675), -12.6, 15, 0.488, 0.469, 2.656),
    ("torso", (-0.367, 0.014, 1.734), -6.0, 14, 0.464, 0.487, 3.062),
    ("torso", (-0.877, -0.024, 1.783), 1.4, 11, 0.584, 0.616, 4.666),
    ("tail_1", (-1.394, 0.020, 1.783), 3.7, 13, 0.600, 0.580, 6.103),
    ("tail_2", (-1.880, -0.019, 1.733), 6.8, 13, 0.446, 0.530, 3.044),
    ("tail_2", (-2.292, 0.023, 1.719), 6.8, 11, 0.428, 0.373, 2.519),
    ("tail_3", (-2.608, -0.023, 1.689), 11.8, 12, 0.272, 0.239, 0.702),
    ("tail_3", (-2.802, 0.023, 1.654), 13.2, 8, 0.206, 0.169, 0.428),
    ("tail_4", (-2.944, -0.022, 1.632), 13.5, 6, 0.114, 0.096, 0.118),
]
# Two pairs of tail spikes, both on the last link: base and tip of the left bone, and liters of one spike outside the skin
# with its horn, the mean of left and right.
SPIKES = [
    ((-3.030, 0.029, 1.597), (-3.219, 0.315, 1.756), 0.738),
    ((-3.217, 0.022, 1.568), (-3.449, 0.226, 1.730), 0.550),
]


def _vec(values):
    return " ".join(f"{v:.5g}" for v in values)


def _mesh(asset, body, name, vertices, faces, material, uv=None, mass=0.0):
    attrs = {"name": name, "vertex": _vec(np.ravel(vertices)), "face": _vec(np.ravel(faces))}
    if uv is not None:
        attrs["texcoord"] = _vec(np.ravel(uv))
    SubElement(asset, "mesh", attrs)
    return SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        material=material,
        group="1",
        mass=f"{mass:.7g}",
        contype="0",
        conaffinity="0",
    )


def _materials(asset):
    # MuJoCo builds this fine stipple at load time; the file stays self-contained.
    # Its colours and markings are an artistic reconstruction.
    SubElement(
        asset,
        "texture",
        name="hide_gradient",
        type="2d",
        builtin="gradient",
        width="2048",
        height="256",
        rgb1=".65 .58 .415",
        rgb2=".375 .370 .259",
        mark="random",
        markrgb=".445 .422 .296",
        random=".28",
    )
    SubElement(
        asset, "material", name="hide", texture="hide_gradient", texuniform="false", specular=".12", shininess=".12"
    )
    colours = {
        "keratin": ".385 .326 .236",
        "jaw": ".534 .485 .347",
        "orbit": ".323 .286 .204",
        "iris": ".62 .40 .165",
        "pupil": ".045 .040 .031",
        "nostril": ".163 .142 .105",
        "spike": ".522 .456 .343",
        "plate_0": ".478 .264 .180",
        "plate_1": ".518 .291 .202",
        "plate_2": ".498 .286 .193",
        "plate_3": ".465 .275 .193",
    }
    SubElement(
        asset,
        "texture",
        name="blade_gradient",
        type="2d",
        builtin="gradient",
        width="32",
        height="128",
        rgb1="1 .97 .93",
        rgb2=".69 .61 .56",
    )
    for name, rgb in colours.items():
        mat = SubElement(asset, "material", name=name, rgba=rgb + " 1", specular=".14", shininess=".15")
        if name.startswith("plate_"):
            mat.set("texture", "blade_gradient")


def _profile(stations, x):
    """Shape-preserving cubic interpolation of transverse outlines."""
    table = np.asarray(stations)
    index = min(max(0, np.searchsorted(table[:, 0], x, side="right") - 1), len(table) - 2)
    spans = np.diff(table[:, 0])
    slopes = np.diff(table[:, 1:], axis=0) / spans[:, None]
    a, b = table[index], table[index + 1]
    h = b[0] - a[0]
    t = np.clip((x - a[0]) / h, 0, 1)

    def tangent(i):
        if i == 0 or i == len(table) - 1:
            return slopes[0 if i == 0 else -1]
        left, right = slopes[i - 1], slopes[i]
        same = left * right > 0
        result = np.zeros_like(left)
        result[same] = 2 / (1 / left[same] + 1 / right[same])
        return result

    return (
        (2 * t**3 - 3 * t**2 + 1) * a[1:]
        + (t**3 - 2 * t**2 + t) * h * tangent(index)
        + (-2 * t**3 + 3 * t**2) * b[1:]
        + (t**3 - t**2) * h * tangent(index + 1)
    )


def _head(stations):
    """The cuts of the head in the form of the other tables."""
    return [(x, width, low, high, (low + high) / 2, HEAD_EXPONENT, HEAD_EXPONENT) for x, width, low, high in stations]


# One outline from tail to beak. The first cut of the skull lies above the throat and would leave a notch in the skin. The
# closed outline also holds the lower jaw and the mouth: it gives the head its weight and its hidden body.
HIDE = TAIL + TRUNK + NECK + _head(SKULL[1:])
CLOSED = TAIL + TRUNK + NECK + _head([(x, w, min(low, _profile(DENTARY, x)[1]), high) for x, w, low, high in SKULL[1:]])


def section(stations, x):
    """One cut through an outline: width, bottom, top, height of the widest place and the two exponents.

    It is the mean over 2 cm to both sides, as far as the table reaches. This rounds the front corner of the hip blades to
    the soft shoulder that skin makes of it.
    """
    reach = min(0.02, x - stations[0][0], stations[-1][0] - x)
    return (_profile(stations, x - reach) + 2 * _profile(stations, x) + _profile(stations, x + reach)) / 4


def _slices(stations, start, end):
    """Where a skin is cut. From slice to slice it runs straight, at most 60 mm far and 1.5 mm beside the outline."""
    cuts = [start, *(x for x, *_ in stations if start < x < end), end]
    i = 0
    while i < len(cuts) - 1:
        a, b = cuts[i : i + 2]
        middle = (a + b) / 2
        beside = section(stations, middle) - (section(stations, a) + section(stations, b)) / 2
        if b - a > 0.06 or np.abs(beside[:4]).max() > 0.0015:
            cuts.insert(i + 1, middle)
        else:
            i += 1
    return cuts


def half_width(cut, z):
    """Half width of one cut at the heights z, zero above and below it."""
    width, bottom, top, widest, below, above = cut
    low = z < widest
    share = np.where(low, (widest - z) / (widest - bottom), (z - widest) / (top - widest))
    power = np.where(low, below, above)
    return width * np.maximum(1 - share**power, 0) ** (1 / power)


def _ring(cut, angular):
    """Points (y, z) round one cut at even distances, from the top over the left side.

    A light smoothing rounds the edge of the shelf over the hip blades. The greatest width, the top and the bottom stay
    exact.
    """
    width, bottom, top, widest, below, above = cut
    angle = np.linspace(0, pi / 2, 200)
    rise, out = np.cos(angle), np.sin(angle)
    y = np.concatenate((out ** (2 / above), out[-2::-1] ** (2 / below)))
    z = np.concatenate(((top - widest) * rise ** (2 / above), (bottom - widest) * rise[-2::-1] ** (2 / below)))
    way = np.concatenate(([0], np.cumsum(np.hypot(width * np.diff(y), np.diff(z)))))
    even = np.linspace(0, way[-1], angular // 2 + 1)
    y, z = np.interp(even, way, y), np.interp(even, way, z)
    y, z = np.concatenate((y, -y[-2:0:-1])), np.concatenate((z, z[-2:0:-1]))
    y, z = ((np.roll(v, 1) + 2 * v + np.roll(v, -1)) / 4 for v in (y, z))
    return width * y / y.max(), bottom + (top - bottom) * (z - z.min()) / np.ptp(z)


def _loft_surface(stations, origin, *, span=None, angular=40):
    xs = _slices(stations, *(span or (stations[0][0], stations[-1][0])))
    vertices, faces, uv = [], [], []
    for i, x in enumerate(xs):
        cut = section(stations, x)
        _, bottom, top, *_ = cut
        rz = (top - bottom) / 2
        for j, (y, z) in enumerate(zip(*_ring(cut, angular), strict=True)):
            d = min(1.0, max(-1.0, (z - bottom) / rz - 1))
            vertices.append((x - origin[0], y, z - origin[2]))
            # Map the flanks to one continuous region of the procedural texture.
            # Along the body each texel spans ~7 mm; narrower segments cover a
            # smaller range across the texture so the grain also reads on the neck.
            u = 0.50 + 0.067 * (x + 0.85) + 0.0018 * sin(10 * vertices[-1][2] + 1.3 * x) + 0.0012 * vertices[-1][1]
            bar = (0.5 + 0.5 * cos(11.5 * x + 1.1 * d)) ** 3 * exp(-(((d - 0.33) / 0.52) ** 2))
            v = 0.712 + 0.218 * (2 * asin(d) / pi) * min(1, sqrt(rz / 0.43)) + 0.075 * bar
            uv.append((u, v))
            k = (j + 1) % angular
            if i:
                before = (i - 1) * angular
                here = i * angular
                faces.extend(((before + j, here + j, here + k), (before + j, here + k, before + k)))
    for ring, reverse in ((0, False), (len(xs) - 1, True)):
        idx = ring * angular
        center = len(vertices)
        _, bottom, top, *_ = section(stations, xs[ring])
        vertices.append((xs[ring] - origin[0], 0, 0.5 * (bottom + top) - origin[2]))
        uv.append((0.5, 0.5))
        for j in range(angular):
            front = (idx + j, idx + (j + 1) % angular)
            faces.append((center, *(front[::-1] if reverse else front)))
    return vertices, faces, uv


def _loft(asset, body, name, stations, origin, material, span=None):
    vertices, faces, uv = _loft_surface(stations, origin, span=span)
    return _mesh(asset, body, name, vertices, faces, material, uv)


def _skin(asset):
    """A continuous hide blends between simulated links across their pivots."""
    vertices, faces, uv = _loft_surface(HIDE, (0.0, 0.0, 0.0), span=(TAIL_TIP[0], BEAK))
    skin = SubElement(
        asset,
        "skin",
        name="axial_hide",
        group="1",
        material="hide",
        vertex=_vec(np.ravel(vertices)),
        face=_vec(np.ravel(faces)),
        texcoord=_vec(np.ravel(uv)),
    )
    bones = [(f"tail_{i}", TAIL_JOINTS[i - 1]) for i in (4, 3, 2, 1)]
    bones += [("torso", (0.0, 0.0, ROOT_HEIGHT)), ("neck", NECK_JOINT)]
    # Neighbour pairs share each joint across a short band. The weights form
    # a partition of unity, including through yaw and pitch in a walking pose.
    pivots = [pivot[0] for name, pivot in bones if name != "torso"]
    x = np.array(vertices)[:, 0]
    right = [
        np.clip((x - (pivot - radius)) / (2 * radius), 0, 1)
        for pivot, radius in zip(pivots, (0.09, 0.11, 0.13, 0.18, 0.14))
    ]
    right = [t * t * (3 - 2 * t) for t in right]
    weights = [1 - right[0]] + [a - b for a, b in zip(right, right[1:])] + [right[-1]]
    for (name, pos), weight in zip(bones, weights):
        indices = np.flatnonzero(weight > 0.0)
        SubElement(
            skin,
            "bone",
            body=name,
            bindpos=_vec(pos),
            bindquat="1 0 0 0",
            vertid=_vec(indices),
            vertweight=_vec(weight[indices]),
        )


def _ellipsoid(body, name, centre, radii, material):
    return SubElement(
        body,
        "geom",
        name=name,
        type="ellipsoid",
        pos=_vec(centre),
        size=_vec(radii),
        material=material,
        contype="0",
        conaffinity="0",
        mass="0",
        group="1",
    )


def _proxy(body, name, part, origin):
    """A hidden ellipsoid carries the flesh of one stretch of the body and touches the ground in its place.

    It stands at the center of mass of this flesh and lies along the line through the middles of its cuts. It is as long
    as an ellipsoid with the same spread of mass along the body, and as wide and high as the closed outline at its center.
    """
    slope = atan(part.spread[0, 2] / part.spread[0, 0])
    width, bottom, top, *_ = section(CLOSED, part.center[0])
    return SubElement(
        body,
        "geom",
        name="axial_collision_" + name,
        type="ellipsoid",
        pos=_vec(part.center - origin),
        euler=_vec((0, -slope, 0)),
        size=_vec((sqrt(5 * part.spread[0, 0]) / cos(slope), width, (top - bottom) / 2 * cos(slope))),
        mass=f"{part.mass:.7g}",
        group="3",
        rgba="0 0 0 0",
        contype="2",
        conaffinity="1",
    )


def _site(body, name, pos):
    SubElement(body, "site", name=name, pos=_vec(pos), size=".005", rgba="0 0 0 0", group="4")


def _hinge(body, name, axis, spring, limit):
    stiffness, damping = spring
    SubElement(
        body,
        "joint",
        name=name,
        type="hinge",
        axis=axis,
        stiffness=f"{stiffness:g}",
        damping=f"{damping:g}",
        range=f"{-limit} {limit}",
        limited="true",
    )


def plate_surface(index):
    """Closed surface of one plate in the neutral pose: a thick root, tapered margins, high blade and longitudinal keel."""
    _, base, pitch, lean, length, height, _ = PLATES[index - 1]
    pitch, lean = radians(pitch), copysign(radians(lean), base[1])
    forward = np.array((cos(pitch), 0, sin(pitch)))
    up = np.array((-sin(pitch) * cos(lean), sin(lean), cos(pitch) * cos(lean)))
    out = np.cross(up, forward)
    # The anterior margin faces +x; the point sweeps caudally. Small cervical
    # plates are more rounded, while large pelvic ones are broad rhomboids.
    if index <= 5:
        # Low rounded, oval cervical plates.
        profile = [
            (-0.33, -0.08),
            (0.27, -0.08),
            (0.43, 0.12),
            (0.47, 0.40),
            (0.41, 0.65),
            (0.25, 0.84),
            (0.08, 0.976),
            (-0.08, 1),
            (-0.25, 0.88),
            (-0.41, 0.67),
            (-0.48, 0.40),
            (-0.44, 0.15),
        ]
    elif index >= 16:
        # The distal caudal series is proportionally narrow and recurved.
        profile = [
            (-0.31, -0.08),
            (0.30, -0.08),
            (0.43, 0.13),
            (0.41, 0.34),
            (0.28, 0.59),
            (0.02, 0.82),
            (-0.27, 1),
            (-0.36, 0.98),
            (-0.38, 0.83),
            (-0.45, 0.58),
            (-0.48, 0.35),
            (-0.41, 0.12),
        ]
    else:
        # Broad trunk plates expand in their lower half and form an off-centre
        # apex. The pelvic series is especially tall and asymmetric.
        peak = -0.08 - 0.17 * exp(-(((base[0] + 0.84) / 0.54) ** 2))
        profile = [
            (-0.29, -0.08),
            (0.28, -0.08),
            (0.41, 0.10),
            (0.50, 0.28),
            (0.48, 0.42),
            (0.36, 0.60),
            (0.17, 0.79),
            (peak + 0.06, 0.969),
            (peak, 1),
            (peak - 0.06, 0.968),
            (-0.38, 0.73),
            (-0.49, 0.49),
            (-0.50, 0.34),
            (-0.44, 0.17),
            (-0.35, 0.07),
        ]

    def point(u, v, half_thickness):
        # The outlines begin 0.08 below their zero and end at one.
        half_thickness *= length * (1 - 0.57 * v)
        return base + length * u * forward + height * (v + 0.08) / 1.08 * up + half_thickness * out

    vertices, faces, uv = [], [], []
    polygons = [(1.0, 0.009), (0.88, 0.039), (0.58, 0.068), (0.25, 0.085)]
    for side in (-1, 1):
        start = len(vertices)
        for scale, thick in polygons:
            for j, (u, v) in enumerate(profile):
                u = (u + 0.06) * scale - 0.06
                v = (v - 0.39) * scale + 0.39
                ridge = 0.008 * sin(1.9 * j + 0.3 * index) * (1 - scale)
                uv.append((0.5, np.clip(0.88 - 0.7 * v - 0.08 * sin(j * 1.9) - 0.09 * (1 - scale), 0.02, 0.98)))
                vertices.append(point(u, v, side * (thick + ridge)))
        n = len(profile)
        for ring in range(len(polygons) - 1):
            for i in range(n):
                a, b = start + ring * n + i, start + ring * n + (i + 1) % n
                faces.extend(((a, b, b + n), (a, b + n, a + n)))
        cap = len(vertices)
        uv.append((0.5, 0.46))
        vertices.append(point(-0.06, 0.39, side * 0.107))
        edge = start + (len(polygons) - 1) * n
        for i in range(n):
            faces.append((edge + i, edge + (i + 1) % n, cap))
        if side == 1:
            split = (len(polygons) - 1) * n * 2 + n
            faces[-split:] = [tuple(reversed(f)) for f in faces[-split:]]
    opposite = len(vertices) // 2
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((j, i, i + opposite), (j, i + opposite, j + opposite)))
    return np.array(vertices), faces, uv


def spike_surface(pair, side):
    """Closed surface of one tail spike in the neutral pose. Pairs count from the front, side is 1 left and -1 right."""
    a, b = (np.array(end) * (1, side, 1) for end in SPIKES[pair - 1][:2])
    d = b - a
    direction = d / np.linalg.norm(d)
    cross = np.cross(direction, (0.0, 0.0, 1.0))
    cross /= np.linalg.norm(cross)
    up = np.cross(direction, cross)
    vertices, faces = [], []
    # Rounded root and slight upward bow to the bony core.
    for k, (t, radius) in enumerate(((0.0, 0.038), (0.11, 0.049), (0.35, 0.043), (0.66, 0.027), (0.89, 0.011))):
        for j in range(12):
            theta = 2 * pi * j / 12
            p = a + t * d + (0, 0, 0.018 * sin(pi * t)) + radius * (cos(theta) * cross + 0.86 * sin(theta) * up)
            vertices.append(p)
            if k:
                i, ii = (k - 1) * 12 + j, (k - 1) * 12 + (j + 1) % 12
                faces.extend(((i, ii, ii + 12), (i, ii + 12, i + 12)))
    vertices.extend((a, b))
    for j in range(12):
        faces.extend(((60, (j + 1) % 12, j), (61, 48 + j, 48 + (j + 1) % 12)))
    return np.array(vertices), faces


def add_axial(asset: Element, torso: Element, parts, springs) -> None:
    """Populate the free torso at (0, 0, ROOT_HEIGHT); the axial joints are passive. Parts and springs: see masses.py."""
    root = np.array((0.0, 0.0, ROOT_HEIGHT))
    _materials(asset)
    for name in ("pelvis", "ribs", "chest"):
        _proxy(torso, name, parts[name], root)

    neck_origin = np.array(NECK_JOINT)
    neck = SubElement(torso, "body", name="neck", pos=_vec(neck_origin - root))
    _hinge(neck, "neck_pitch", "0 1 0", springs["neck_pitch"], 0.21)
    _hinge(neck, "neck_yaw", "0 0 1", springs["neck_yaw"], 0.29)
    _loft(asset, neck, "upper_beak", _head(SKULL), neck_origin, "keratin", (BEAK, SKULL[-1][0]))
    _loft(asset, neck, "dentary", _head(DENTARY), neck_origin, "jaw")
    _proxy(neck, "neck", parts["neck"], neck_origin)
    _proxy(neck, "skull", parts["skull"], neck_origin)
    _site(neck, "snout", np.array(SNOUT) - neck_origin)
    for side, tag in ((-1, "r"), (1, "l")):
        # Place on the head, and how far the middle of the mark stands out of the skin.
        for name, x, z, out, radii, material in (
            ("orbit", 1.978, 1.193, -0.004, (0.025, 0.008, 0.014), "orbit"),
            ("iris", 1.979, 1.193, 0.005, (0.011, 0.004, 0.009), "iris"),
            ("pupil", 1.981, 1.193, 0.010, (0.0058, 0.0025, 0.0068), "pupil"),
            ("naris", 2.144, 1.116, -0.001, (0.011, 0.003, 0.0045), "nostril"),
        ):
            skin = half_width(section(HIDE, x), z)
            _ellipsoid(neck, f"{tag}_{name}", (x, side * (skin + out), z) - neck_origin, radii, material)

    places = {"torso": (torso, root), "neck": (neck, neck_origin)}
    parent, previous = torso, root
    for i, pivot in enumerate(np.array(TAIL_JOINTS), 1):
        name = f"tail_{i}"
        link = SubElement(parent, "body", name=name, pos=_vec(pivot - previous))
        _hinge(link, name + "_yaw", "0 0 1", springs[name + "_yaw"], 0.21)
        if name + "_pitch" in springs:
            _hinge(link, name + "_pitch", "0 1 0", springs[name + "_pitch"], 0.14)
        _proxy(link, name, parts[name], pivot)
        places[name] = link, pivot
        parent, previous = link, pivot

    _skin(asset)

    for i, (carrier, *_) in enumerate(PLATES, 1):
        name = f"plate_{i:02d}"
        body, origin = places[carrier]
        vertices, faces, uv = plate_surface(i)
        mass = parts[name].mass if name in parts else 0
        _mesh(asset, body, name, vertices - origin, faces, f"plate_{i % 4}", uv, mass)
        if i == 13:
            _site(body, "plate_apex", vertices[np.argmax(vertices[:, 2])] - origin)

    # The plates of the trunk are weighed together in one hidden ellipsoid with their center of mass and their spread along
    # the three axes. The plates of neck and tail and the spikes carry their own weight.
    armor = parts["trunk_armour_inertia"]
    SubElement(
        torso,
        "geom",
        name="trunk_armour_inertia",
        type="ellipsoid",
        pos=_vec(armor.center - root),
        size=_vec(np.sqrt(5 * np.diag(armor.spread))),
        mass=f"{armor.mass:.7g}",
        contype="0",
        conaffinity="0",
        group="3",
        rgba="0 0 0 0",
    )
    for pair in range(1, len(SPIKES) + 1):
        for side in (-1, 1):
            name = f"caudal_spike_{pair}_{'l' if side > 0 else 'r'}"
            vertices, faces = spike_surface(pair, side)
            _mesh(asset, link, name, vertices - pivot, faces, "spike", mass=parts[name].mass)
    _site(link, "tail_tip", np.array(TAIL_TIP) - pivot)
