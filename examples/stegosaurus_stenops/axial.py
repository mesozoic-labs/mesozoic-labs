"""Axial anatomy of the Stegosaurus reference animal, in meters and kilograms.

The numbers describe the skeleton NHMUK PV R36730 in the neutral pose of the model: x points to the beak. Its bones were
measured and scanned by Maidment, Brassey and Barrett 2015 (doi.org/10.1371/journal.pone.0138352). The scanned mount has
replicas where bones are missing, among them tail vertebrae 4 to 19. Its head is a replica too, because the museum keeps
the loose bones of the real skull apart. Plate 14 was never found and follows another skeleton, USNM 4934. The flesh
round the bones and the standing pose are estimates. How high the head and the end of the tail are held is chosen, and
so is how much muscle fills the flanks round the front corners of the hip blades and the upper edges of the shoulder
blades.

Surface meshes follow the cuts of cross_sections.csv, the tables of the head and the plates of plate_outlines.csv.
Simpler internal shapes follow the same cuts, carry the inertia and detect contact with the ground. The neck and tail
respond to the walk through damped, sprung joints.
"""

import csv
from functools import cache
from math import asin, atan, copysign, cos, exp, pi, radians, sin, sqrt
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement

import numpy as np

# The free torso rests at this height, and the hip joints stand at this x of the neutral pose. Fossil places are
# measured forward from the hip joints: add HIPS_X to compare them with the numbers of this example. Heights are the
# same.
ROOT_HEIGHT = 1.20
HIPS_X = -0.62


def read_table(name):
    """Header and rows of a data file of this folder. The comments in the file name its sources."""
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as file:
        header, *rows = csv.reader(line for line in file if not line.startswith("#"))
    return header, np.array(rows, float)


# Cuts across tail, trunk and neck: x, lowest and highest point, and the half widths at the shares LEVELS of the height.
_header, CUTS = read_table("cross_sections.csv")
LEVELS = np.array(_header[3:], float)
CUTS[:, 0] += HIPS_X
# The 19 plates: the median thickness across each at the shares BLADE_LEVELS of its height, and the points round its
# edge.
_header, _plates = read_table("plate_outlines.csv")
BLADE_LEVELS = np.array(_header[1:7], float)
THICKNESS, OUTLINES = _plates[:, 1:7], _plates[:, 7:].reshape(len(_plates), -1, 2)
# Where a drawn plate has its rings of points, from the edge (1) to its middle (0).
BLADE_RINGS = (1, 0.985, 0.93, 0.78, 0.45)
# The head with its mouth closed, and ahead of x 2.0, the corner of the mouth, only its part above the mouth: x,
# greatest half width, lowest and highest point. DENTARY is the lower jaw ahead of this corner. These sections are
# boxier: superellipses of HEAD_EXPONENT about the middle height. The skull with its beak is 0.375 m long and hangs 20
# degrees beak down. This is the length of the real skull, put together on the computer from CT scans of its loose
# bones. The shape follows the scanned replica in the mount, enlarged by 3 percent to this length. The skin over it is
# an estimate, and how far the head hangs is chosen. The mouth between the two tables stays free. So the cuts ahead of
# its corner have less area than one curve round both jaws: by 9 percent at x 2.0 and by a third at 2.17.
HEAD_EXPONENT = 3.2
SKULL = [
    (1.880, 0.092, 1.085, 1.312),
    (1.910, 0.090, 1.085, 1.295),
    (1.940, 0.087, 1.086, 1.277),
    (1.985, 0.077, 1.086, 1.255),
    (2.010, 0.070, 1.134, 1.240),
    (2.060, 0.056, 1.112, 1.207),
    (2.100, 0.049, 1.095, 1.186),
    (2.130, 0.044, 1.093, 1.166),
    (2.160, 0.036, 1.084, 1.138),
    (2.180, 0.025, 1.084, 1.114),
    (2.190, 0.017, 1.080, 1.098),
    (2.195, 0.009, 1.079, 1.091),
]
DENTARY = [
    (1.975, 0.054, 1.093, 1.150),
    (2.020, 0.050, 1.086, 1.150),
    (2.060, 0.041, 1.079, 1.140),
    (2.100, 0.036, 1.069, 1.125),
    (2.130, 0.031, 1.060, 1.115),
    (2.150, 0.030, 1.057, 1.103),
    (2.160, 0.028, 1.058, 1.095),
    (2.168, 0.023, 1.061, 1.089),
    (2.173, 0.015, 1.065, 1.085),
    (2.176, 0.006, 1.070, 1.080),
]
# The skull meets the neck at the first of these x. BEAK is the rear edge of the horn on the upper beak, by its share of
# the height of the cut: below, it reaches back along the edge of the jaw, and in the middle it leaves the nostril free.
# LOWER_BEAK is that of the horn on the lower jaw. How far both reach is chosen. The drawn skin ends inside the horn, at
# HIDE_END above the mouth and at JAW_END below it.
HEAD = 1.863
BEAK = ((0.1, 2.124), (0.2, 2.145), (0.3, 2.156), (0.55, 2.156), (0.75, 2.150), (0.9, 2.145))
LOWER_BEAK = ((0.05, 2.114), (0.25, 2.123), (0.35, 2.124), (0.55, 2.117))
HIDE_END, JAW_END = 2.17, 2.15
SNOUT = (2.195, 0.0, 1.085)
# Marks on each side of the face: x and height, how far the middle stands out of the skin, half axes along the head, out
# of it and across, the angle by which the front end points down (degrees), and the material. The place and the size of
# the nostril are estimates, and so is the size of the eyeball. What shows of the eye is chosen.
FACE = [
    ("orbit", 1.978, 1.193, 0.0040, (0.0230, 0.0080, 0.0165), 20, "orbit"),
    ("iris", 1.978, 1.193, 0.0050, (0.0180, 0.0067, 0.0132), 20, "iris"),
    ("pupil", 1.978, 1.193, 0.0054, (0.0065, 0.0022, 0.0065), 20, "pupil"),
    ("naris", 2.145, 1.115, 0.0010, (0.0083, 0.0030, 0.0072), 58, "nostril"),
]
TAIL_TIP = (-3.505, 0.0, 1.529)
# Each joint of neck and tail lies midway between the centers of two vertebrae in the standing pose: the last of the
# neck and the first of the back, and tail vertebrae 5 and 6, 14 and 15, 24 and 25, 32 and 33. The mounted skeleton has
# replicas of tail vertebrae 4 to 19.
NECK_JOINT = (0.835, 0.0, 1.168)
TAIL_JOINTS = [(-1.110, 0.0, 1.582), (-1.759, 0.0, 1.615), (-2.469, 0.0, 1.590), (-2.899, 0.0, 1.572)]
# 18 plates were found. Number 14 is chosen: it fills a gap in the row that the describers of the skeleton see and
# another study does not. Each plate belongs to the body that carries the vertebra below it. The middle of its lower
# edge, how far that edge rises to the front and how far the blade leans outward (degrees), and liters of the part
# outside the skin with its horn. The bones in OUTLINES were measured; places and volumes are estimates, sides, lean and
# horn are chosen. Which end is the front follows the photographs of the bones. For 8 to 10 this is a choice, because
# the bones do not settle it. Only the bones are drawn: horn would add some centimeters round the edge. Numbers 8 and 9
# lean so far that they still pass each other when the neck is raised and turned to both of its stops.
PLATES = [
    ("neck", (1.779, -0.012, 1.297), 14.4, 5, 0.034),
    ("neck", (1.731, 0.012, 1.280), 16.7, 5, 0.048),
    ("neck", (1.679, -0.014, 1.266), 17.1, 5, 0.050),
    ("neck", (1.622, 0.013, 1.247), 17.2, 6, 0.058),
    ("neck", (1.538, -0.020, 1.226), 16.3, 8, 0.220),
    ("neck", (1.414, 0.019, 1.191), 13.2, 15, 0.248),
    ("neck", (1.262, -0.017, 1.150), 3.9, 14, 0.539),
    ("neck", (1.084, 0.018, 1.167), -15.9, 15, 1.248),
    ("torso", (0.859, -0.010, 1.302), -35.3, 15, 2.079),
    ("torso", (0.541, 0.012, 1.516), -24.4, 13, 3.582),
    ("torso", (0.110, -0.012, 1.675), -12.6, 15, 2.656),
    ("torso", (-0.367, 0.014, 1.734), -6.0, 14, 3.062),
    ("torso", (-0.877, -0.024, 1.783), 1.4, 11, 4.666),
    ("tail_1", (-1.394, 0.020, 1.783), 3.7, 13, 6.103),
    ("tail_2", (-1.880, -0.019, 1.733), 6.8, 13, 3.044),
    ("tail_2", (-2.292, 0.023, 1.719), 6.8, 11, 2.519),
    ("tail_3", (-2.608, -0.023, 1.689), 11.8, 12, 0.702),
    ("tail_3", (-2.802, 0.023, 1.654), 13.2, 8, 0.428),
    ("tail_4", (-2.944, -0.022, 1.632), 13.5, 6, 0.118),
]
# Two pairs of tail spikes, both on the last link: base and tip of the left bone, how wide it is from front to back and
# from side to side at the shares SPIKE_LEVELS of its length, and liters of one spike outside the skin with its horn,
# the mean of left and right. The bones were measured, their places and directions are estimates, and the horn is
# chosen. As with the plates only the bone is drawn. Its tips are broken off and end bluntly.
SPIKE_LEVELS = (0.05, 0.15, 0.3, 0.5, 0.7, 0.9)
SPIKES = [
    (
        (-3.030, 0.029, 1.597),
        (-3.219, 0.315, 1.756),
        ((0.092, 0.061), (0.090, 0.061), (0.071, 0.052), (0.056, 0.047), (0.040, 0.037), (0.029, 0.025)),
        0.738,
    ),
    (
        (-3.217, 0.022, 1.568),
        (-3.449, 0.226, 1.730),
        ((0.052, 0.050), (0.047, 0.052), (0.045, 0.046), (0.038, 0.038), (0.031, 0.031), (0.025, 0.022)),
        0.550,
    ),
]


def _vec(values):
    return " ".join(f"{v:.5g}" for v in values)


def _mesh(asset, body, name, vertices, faces, material, uv=None, mass=0.0):
    # Without smooth normals MuJoCo lights the thin edges of plates and beak as if they were flat.
    attrs = {"name": name, "smoothnormal": "true", "vertex": _vec(np.ravel(vertices)), "face": _vec(np.ravel(faces))}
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
        mass=f"{mass:.8g}",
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


def section(stations, x):
    """One row of a table at x: interpolated, and averaged over 15 mm to both sides as far as the table reaches.

    The first column of a table is x, and the others can be anything that changes along it. In the tables of the body a
    row is one cut: lowest and highest point, and the half widths at LEVELS. There the mean softens the bends that the
    interpolation leaves at the cuts. The legs use it for their level cuts, with the height in the place of x.
    """
    reach = min(0.015, x - stations[0][0], stations[-1][0] - x)
    return (_profile(stations, x - reach) + 2 * _profile(stations, x) + _profile(stations, x + reach)) / 4


def slices(stations, start, end, tolerance):
    """Where a skin is cut. From slice to slice it runs straight, at most 60 mm far and so close to the outline."""
    cuts = [start, *(x for x, *_ in stations if start < x < end), end]
    i = 0
    while i < len(cuts) - 1:
        a, b = cuts[i : i + 2]
        middle = (a + b) / 2
        beside = section(stations, middle) - (section(stations, a) + section(stations, b)) / 2
        if b - a > 0.06 or np.abs(beside).max() > tolerance:
            cuts.insert(i + 1, middle)
        else:
            i += 1
    return cuts


def half_width(cut, z):
    """Half width of one cut at the heights z, zero above and below it."""
    bottom, top, *widths = cut
    return np.interp((z - bottom) / (top - bottom), LEVELS, widths, left=0, right=0)


def _head(stations):
    """The cuts of the head in the form of CUTS."""
    widths = (1 - np.abs(2 * LEVELS - 1) ** HEAD_EXPONENT) ** (1 / HEAD_EXPONENT)
    return [(x, low, high, *(width * widths)) for x, width, low, high in stations]


def _soften(stations):
    """The cuts of tail, trunk and neck for the drawn skin.

    Most cuts were drawn one by one round the bones, and between two of them the corners of both show as small ridges.
    Skin runs on smoothly, so each cut here is a mean over a twelfth of its height to both sides along the body. The
    second and the third round give back most of what the first one takes off the hip blades. The greatest width of a
    cut stays the same.
    """
    xs = np.array(slices(stations, TAIL_TIP[0], HEAD, 0.004))
    cuts = np.array([_profile(stations, x) for x in xs])
    reach = np.minimum.reduce(((cuts[:, 1] - cuts[:, 0]) / 12, xs - xs[0], xs[-1] - xs))
    steps = np.linspace(-0.8, 0.8, 9)
    share = 1 + np.cos(pi * steps)
    soft = np.zeros_like(cuts)
    for _ in range(3):
        rest = np.column_stack((xs, cuts - soft))
        near = np.array([[_profile(rest, x + step * r) for x, r in zip(xs, reach, strict=True)] for step in steps])
        soft += np.average(near, axis=0, weights=share)
    widths = np.maximum(soft[:, 2:], 0)
    greatest = widths.max(axis=1, keepdims=True)
    widths += (cuts[:, 2:].max(axis=1, keepdims=True) - greatest) * (widths / greatest) ** 8
    return np.column_stack((xs, soft[:, :2], widths))


# One outline from tail to beak, open at the mouth. The closed outline also holds the lower jaw and the mouth: it gives
# the head its weight and its hidden body.
HIDE = np.vstack((CUTS, _head(SKULL)))
CLOSED = np.vstack((CUTS, _head([(x, w, min(low, _profile(DENTARY, x)[1]), high) for x, w, low, high in SKULL])))


def _under_horn(cuts, start):
    """The same table, but 2.5 mm deeper ahead of start, where the horn of the beak covers the skin."""
    cuts = np.array(cuts)
    covered = cuts[:, 0] > start
    cuts[covered, 1:3] += 0.0025, -0.0025
    cuts[covered, 3:] = np.maximum(cuts[covered, 3:] - 0.0025, 0)
    return cuts


@cache
def drawn_hide():
    """The outline of the drawn hide, smoother than HIDE.

    It is made on the first call, because this takes half a second and only the drawing needs it.
    """
    return _under_horn(np.vstack((_soften(HIDE), HIDE[HIDE[:, 0] > HEAD])), BEAK[0][1])


def _ring(cut, points):
    """Points (y, z) round one cut, from the top over the left side.

    Skin rounds the corners of the cut: each point is the mean of 1.5 percent of the way round on both sides of it. A
    second round gives back what the first one takes off broad bends. What is still missing at the ridge, the belly and
    the widest place comes back there, so height and greatest width stay exact. The points stand closer together where
    the outline bends.
    """
    bottom, top, *widths = cut
    y = np.concatenate(([0], widths[::-1], [0]))
    z = bottom + (top - bottom) * np.concatenate(([1], LEVELS[::-1], [0]))
    way = np.concatenate(([0], np.cumsum(np.hypot(np.diff(y), np.diff(z)))))
    even = np.linspace(0, way[-1], 201)
    y, z = np.interp(even, way, y), np.interp(even, way, z)

    def rounded(line, turn):
        # Beyond the top and the bottom the outline goes on as on the other side.
        line = np.concatenate((turn * line[6:0:-1], line, turn * line[-2:-8:-1]))
        return np.convolve(line, np.full(13, 1 / 13), "valid")

    for line, turn in ((y, -1), (z, 1)):
        once = rounded(line, turn)
        line[:] = once + rounded(line - once, turn)
    y[[0, -1]] = 0
    share = (z - z[-1]) / (z[0] - z[-1])
    z += (top - z[0]) * share**8 + (bottom - z[-1]) * (1 - share) ** 8
    y += (max(widths) - y.max()) * (y / y.max()) ** 8
    step = np.hypot(np.diff(y), np.diff(z))
    bend = np.abs(np.diff(np.unwrap(np.arctan2(np.diff(z), np.diff(y)))))
    # A step counts by its length and by the bends at both of its ends.
    share = step / step.sum() + 0.35 * (np.append(bend, 0) + np.insert(bend, 0, 0)) / bend.sum()
    way = np.concatenate(([0], np.cumsum(share)))
    even = np.linspace(0, way[-1], points // 2 + 1)
    y, z = np.interp(even, way, y), np.interp(even, way, z)
    return np.concatenate((y, -y[-2:0:-1])), np.concatenate((z, z[-2:0:-1]))


def _loft_surface(stations, xs, origin, edge=None, angular=56):
    """Closed surface through the outline of a table at xs. An edge of (share of the height, x) can bend its start."""
    start, end = xs[0], xs[-1]
    vertices, faces, uv = [], [], []
    for i, middle in enumerate(xs):
        cut = section(stations, middle)
        bottom, top, *_ = cut
        rz = (top - bottom) / 2
        for j, (y, z) in enumerate(zip(*_ring(cut, angular), strict=True)):
            d = min(1.0, max(-1.0, (z - bottom) / rz - 1))
            x = middle
            if edge:
                x = end - (end - x) * (end - np.interp((d + 1) / 2, *zip(*edge, strict=True))) / (end - start)
                y, z = (side[j] for side in _ring(section(stations, x), angular))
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
        bottom, top, *_ = section(stations, xs[ring])
        vertices.append((xs[ring] - origin[0], 0, 0.5 * (bottom + top) - origin[2]))
        uv.append((0.5, 0.5))
        for j in range(angular):
            front = (idx + j, idx + (j + 1) % angular)
            faces.append((center, *(front[::-1] if reverse else front)))
    return vertices, faces, uv


def _loft(asset, body, name, stations, start, end, origin, material, edge=None):
    xs = slices(stations, start, end, 0.001)
    vertices, faces, uv = _loft_surface(stations, xs, origin, edge)
    return _mesh(asset, body, name, vertices, faces, material, uv)


def _skin(asset):
    """A continuous hide blends between simulated links across their pivots."""
    hide = drawn_hide()
    xs = slices(hide, TAIL_TIP[0], HEAD, 0.004)[:-1] + slices(hide, HEAD, HIDE_END, 0.001)
    vertices, faces, uv = _loft_surface(hide, xs, (0.0, 0.0, 0.0))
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


def _on_face(body, name, side, x, z, out, radii, down, origin, material):
    """An ellipsoid that lies flat on the skin of the head. Side is 1 left and -1 right."""

    def skin(x, z):
        return half_width(section(drawn_hide(), x), z)

    step = 0.005
    forward = np.array((2 * step, skin(x + step, z) - skin(x - step, z), 0))
    upward = np.array((0, skin(x, z + step) - skin(x, z - step), 2 * step))
    outward = np.cross(upward, forward)
    outward /= np.linalg.norm(outward)
    forward /= np.linalg.norm(forward)
    along = cos(down) * forward - sin(down) * np.cross(forward, outward)
    center = np.array((x, skin(x, z), z)) + (out - radii[1]) * outward
    geom = _ellipsoid(body, name, center * (1, side, 1) - origin, radii, material)
    geom.set("xyaxes", _vec((*(along * (1, side, 1)), *(outward * (1, side, 1)))))


def _proxy(body, name, part, origin):
    """A hidden ellipsoid carries the flesh of one stretch of the body and touches the ground in its place.

    It stands at the center of mass of this flesh and lies along the line through the middles of its cuts. It is as long
    as an ellipsoid with the same spread of mass along the body, and as wide and high as the closed outline at its
    center.
    """
    slope = atan(part.spread[0, 2] / part.spread[0, 0])
    bottom, top, *widths = section(CLOSED, part.center[0])
    return SubElement(
        body,
        "geom",
        name="axial_collision_" + name,
        type="ellipsoid",
        pos=_vec(part.center - origin),
        euler=_vec((0, -slope, 0)),
        size=_vec((sqrt(5 * part.spread[0, 0]) / cos(slope), max(widths), (top - bottom) / 2 * cos(slope))),
        mass=f"{part.mass:.8g}",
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


def _blade(thickness, outline):
    """Closed surface of one plate in its own plane, x forward and y up, with half its thickness on each side as z.

    The scanned bones grow thicker with the square root of the distance from their edge, so the edge is thin and round.
    One factor for each height brings the median across the plate to the thickness measured there. It grows toward the
    foot, where the bones swell.
    """
    onward = np.roll(outline, -1, axis=0)

    def root(points):
        way, beside = onward - outline, points[:, None] - outline
        share = np.clip((beside * way).sum(axis=2) / (way**2).sum(axis=1), 0, 1)
        return np.sqrt(np.linalg.norm(beside - share[..., None] * way, axis=2).min(axis=1))

    height = outline[:, 1].max()
    factors = []
    for level, median in zip(BLADE_LEVELS * height, thickness, strict=True):
        crossed = (outline[:, 1] > level) != (onward[:, 1] > level)
        (x0, y0), (x1, y1) = outline[crossed].T, onward[crossed].T
        ends = x0 + (level - y0) / (y1 - y0) * (x1 - x0)
        across = np.linspace(ends.min(), ends.max(), 101)
        factors.append(median / np.median(root(np.column_stack((across, np.full(101, level))))))

    # Rings shrink from the edge to the middle of the plate, from where its whole edge is in sight.
    middle, count = outline.mean(axis=0), len(outline)
    flat = np.vstack([middle + share * (outline - middle) for share in BLADE_RINGS] + [middle])
    half = np.interp(flat[:, 1] / height, BLADE_LEVELS, factors) * root(flat) / 2
    faces = []
    for start in range(0, len(flat) - 1 - count, count):
        for i in range(count):
            a, b = start + i, start + (i + 1) % count
            faces.extend(((a, b, b + count), (a, b + count, a + count)))
    start = len(flat) - 1 - count
    faces.extend((start + i, start + (i + 1) % count, len(flat) - 1) for i in range(count))
    # Both sides share the points of the edge.
    behind = np.concatenate((np.arange(count), len(flat) + np.arange(len(flat) - count)))
    faces += [tuple(behind[list(face)][::-1]) for face in faces]
    return np.vstack((np.column_stack((flat, half)), np.column_stack((flat, -half))[count:])), faces


def plate_surface(index):
    """Closed surface of one plate in the neutral pose, the bone without horn."""
    _, base, pitch, lean, _ = PLATES[index - 1]
    pitch, lean = radians(pitch), copysign(radians(lean), base[1])
    forward = np.array((cos(pitch), 0, sin(pitch)))
    up = np.array((-sin(pitch) * cos(lean), sin(lean), cos(pitch) * cos(lean)))
    points, faces = _blade(THICKNESS[index - 1], OUTLINES[index - 1])
    vertices = base + points @ np.array((forward, up, np.cross(forward, up)))
    # The texture runs from light at the foot to dark at the top.
    uv = [(0.5, 0.88 - 0.7 * y / points[:, 1].max()) for y in points[:, 1]]
    return vertices, faces, uv


def spike_surface(pair, side):
    """Closed surface of one tail spike in the neutral pose. Pairs count from the front, side is 1 left and -1 right."""
    base, tip, widths, _ = SPIKES[pair - 1]
    base, way = np.array(base) * (1, side, 1), (np.array(tip) - base) * (1, side, 1)
    # The front edge is as far forward as it can be square to the spike.
    front = (1, 0, 0) - way[0] / (way @ way) * way
    front /= np.linalg.norm(front)
    beside = np.cross(way, front) / np.linalg.norm(way)
    # The foot reaches 13 mm farther, so that its edge ends inside the tail. The last twentieth of the tip rounds off.
    shares = np.array((-0.035, *SPIKE_LEVELS, 0.95, 0.985))
    widths = np.array((widths[0], *widths, widths[-1], widths[-1])) / 2
    widths[-2:] *= ((0.87,), (0.55,))
    count = 16
    angles = 2 * pi * np.arange(count) / count
    vertices = [
        base + share * way + np.outer(np.cos(angles), wide * front) + np.outer(np.sin(angles), deep * beside)
        for share, (wide, deep) in zip(shares, widths, strict=True)
    ]
    vertices = np.vstack((*vertices, base + shares[0] * way, base + way))
    faces = []
    last = (len(shares) - 1) * count
    for i in range(count):
        k = (i + 1) % count
        for start in range(0, last, count):
            faces += [(start + i, start + k, start + count + k), (start + i, start + count + k, start + count + i)]
        faces += [(last + count, k, i), (last + count + 1, last + i, last + k)]
    return vertices, faces


def add_axial(asset: Element, torso: Element, parts, springs) -> None:
    """Populate the free torso at (0, 0, ROOT_HEIGHT). The axial joints are passive. Parts, springs: see masses.py."""
    root = np.array((0.0, 0.0, ROOT_HEIGHT))
    _materials(asset)
    for name in ("pelvis", "ribs", "chest"):
        _proxy(torso, name, parts[name], root)

    neck_origin = np.array(NECK_JOINT)
    neck = SubElement(torso, "body", name="neck", pos=_vec(neck_origin - root))
    _hinge(neck, "neck_pitch", "0 1 0", springs["neck_pitch"], 0.21)
    _hinge(neck, "neck_yaw", "0 0 1", springs["neck_yaw"], 0.29)
    _loft(asset, neck, "upper_beak", HIDE, BEAK[0][1], SNOUT[0], neck_origin, "keratin", BEAK)
    jaw = _head(DENTARY)
    _loft(asset, neck, "dentary", _under_horn(jaw, LOWER_BEAK[0][1]), DENTARY[0][0], JAW_END, neck_origin, "jaw")
    _loft(asset, neck, "lower_beak", jaw, LOWER_BEAK[0][1], DENTARY[-1][0], neck_origin, "keratin", LOWER_BEAK)
    _proxy(neck, "neck", parts["neck"], neck_origin)
    _proxy(neck, "skull", parts["skull"], neck_origin)
    _site(neck, "snout", np.array(SNOUT) - neck_origin)
    for tag, side in (("r", -1), ("l", 1)):
        for name, x, z, out, radii, down, material in FACE:
            _on_face(neck, f"{tag}_{name}", side, x, z, out, radii, radians(down), neck_origin, material)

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

    # The plates of the trunk are weighed together in one hidden ellipsoid with their center of mass and their spread
    # along the three axes. The plates of neck and tail and the spikes carry their own weight.
    armor = parts["trunk_armour_inertia"]
    SubElement(
        torso,
        "geom",
        name="trunk_armour_inertia",
        type="ellipsoid",
        pos=_vec(armor.center - root),
        size=_vec(np.sqrt(5 * np.diag(armor.spread))),
        mass=f"{armor.mass:.8g}",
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
