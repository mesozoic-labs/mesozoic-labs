"""Generate textured surface meshes in meters around a separately defined rigid plant.

Every part is a closed net of triangles through measured cuts.  One hide runs from the tail tip to the snout.  Legs and
arms are nets of their own that begin inside the trunk.  The hide of the trunk swells over the root of each limb, so that
limb and flank share one surface there, and both follow the same share of the moving bone.  Only the left half is written
down; the right half is its mirror image.  Pigmentation is an artistic choice.
"""

import struct
import zlib
from bisect import bisect_right
from math import cos, hypot, pi, radians, sin, sqrt
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree.ElementTree import SubElement

if TYPE_CHECKING or __package__:
    from .proportions import (
        FIRST_TOE_TIP,
        HEEL_PAD,
        LEG_FLESH,
        LEG_SQUARENESS,
        SQUARENESS,
        STATIONS,
        TAIL_TIP,
        TOES,
        half_width,
    )
else:  # Allow a direct, standard-library-only invocation.
    from proportions import (
        FIRST_TOE_TIP,
        HEEL_PAD,
        LEG_FLESH,
        LEG_SQUARENESS,
        SQUARENESS,
        STATIONS,
        TAIL_TIP,
        TOES,
        half_width,
    )

TAU = 2 * pi

# Cuts of the head in millimeters: x along the upper tooth row from the jaw joint, z up from it.  Each row is one cut:
# x, middle of the roof, half width at the edge of the roof, roof at 0.54, 0.78 and 0.91 of that width and at the edge,
# half widths at six heights between edge and lip, lip or cheek edge (y, z), half widths of the lower jaw at 0.3, 0.62 and
# 0.92 of its depth, its lower edge (y, z), middle of the throat.
SKULL_CUTS = (
    (-30, 357, 104, 341, 324, 308, 290, 114, 125, 130, 134, 138, 140, 136, -8, 130, 112, 82, 52, -71, -72),
    (-10, 354, 106, 340, 324, 308, 293, 118, 130, 131, 131, 142, 148, 145, -8, 139, 124, 96, 60, -71, -71),
    (10, 351, 108, 338, 323, 308, 295, 121, 134, 134, 133, 145, 154, 152, -8, 147, 134, 108, 66, -72, -71),
    (40, 345, 113, 341, 327, 314, 301, 127, 137, 138, 140, 147, 155, 155, -3, 152, 139, 115, 66, -75, -73),
    (65, 337, 115, 337, 324, 312, 303, 131, 139, 138, 140, 147, 154, 153, 0, 151, 137, 113, 65, -82, -79),
    (90, 318, 118, 321, 318, 314, 307, 134, 139, 137, 139, 144, 152, 150, 2, 148, 135, 111, 64, -92, -88),
    (115, 306, 117, 312, 315, 312, 309, 129, 134, 132, 134, 141, 148, 146, 5, 144, 132, 108, 62, -102, -97),
    (140, 301, 108, 305, 307, 307, 306, 113, 116, 116, 124, 136, 143, 141, 10, 139, 127, 104, 60, -105, -100),
    (158, 299, 92, 299, 300, 301, 301, 97, 102, 99, 107, 125, 138, 136, 15, 134, 123, 100, 58, -106, -101),
    (169, 298, 89, 299, 302, 307, 309, 95, 99, 96, 100, 117, 135, 133, 18, 131, 120, 97, 57, -107, -102),
    (177, 297, 90, 299, 305, 321, 327, 96, 97, 95, 94, 111, 132, 130, 20, 128, 118, 95, 56, -108, -103),
    (188, 297, 93, 300, 309, 331, 339, 98, 96, 94, 92, 108, 129, 126, 25, 125, 115, 93, 55, -107, -102),
    (200, 296, 96, 301, 312, 333, 341, 100, 95, 94, 91, 106, 125, 122, 31, 121, 112, 90, 54, -106, -101),
    (214, 296, 96, 301, 312, 330, 337, 99, 94, 93, 93, 105, 120, 117, 38, 115, 107, 87, 52, -105, -101),
    (228, 295, 94, 300, 310, 325, 331, 98, 93, 93, 95, 103, 114, 111, 44, 109, 102, 83, 52, -103, -100),
    (243, 294, 92, 299, 308, 320, 325, 95, 90, 90, 94, 101, 108, 106, 52, 103, 96, 80, 52, -102, -101),
    (260, 294, 88, 298, 306, 315, 318, 92, 87, 86, 90, 97, 103, 100, 61, 97, 91, 76, 52, -101, -100),
    (278, 293, 83, 296, 302, 311, 314, 86, 81, 78, 82, 91, 98, 95, 72, 94, 88, 72, 55, -96, -97),
    (297, 292, 76, 294, 299, 306, 309, 79, 75, 74, 77, 85, 94, 92, 75, 90, 85, 69, 56, -89, -91),
    (318, 290, 69, 292, 296, 301, 303, 72, 70, 71, 74, 81, 91, 90, 74, 87, 82, 66, 53, -81, -83),
    (340, 289, 67, 290, 294, 297, 299, 66, 66, 67, 71, 80, 90, 89, 68, 86, 80, 64, 51, -72, -74),
    (370, 287, 63, 288, 291, 293, 294, 63, 64, 65, 69, 78, 88, 87, 61, 85, 79, 61, 49, -58, -59),
    (400, 285, 56, 286, 289, 291, 292, 57, 59, 62, 66, 75, 87, 86, 53, 84, 78, 59, 47, -46, -47),
    (430, 283, 44, 285, 288, 290, 291, 46, 53, 59, 63, 75, 86, 85, 46, 83, 77, 56, 44, -39, -40),
    (460, 279, 31, 282, 284, 284, 285, 37, 50, 61, 70, 78, 84, 83, 44, 81, 74, 52, 41, -35, -36),
    (490, 271, 26, 274, 275, 276, 276, 31, 42, 50, 65, 71, 81, 80, 45, 79, 72, 48, 37, -31, -32),
    (515, 263, 24, 266, 267, 268, 268, 27, 35, 43, 60, 70, 77, 76, 48, 75, 67, 46, 34, -27, -29),
    (540, 254, 24, 255, 255, 255, 255, 25, 30, 39, 51, 66, 72, 71, 53, 70, 64, 42, 30, -23, -24),
    (565, 245, 22, 243, 242, 241, 241, 23, 26, 34, 51, 62, 65, 64, 58, 64, 57, 37, 24, -19, -20),
    (585, 235, 18, 233, 232, 231, 231, 19, 21, 30, 49, 56, 61, 60, 59, 59, 51, 33, 18, -15, -16),
    (605, 223, 14, 221, 220, 219, 218, 15, 18, 29, 44, 52, 56, 55, 59, 54, 47, 30, 14, -7, -8),
    (625, 201, 12, 198, 196, 196, 195, 15, 20, 32, 40, 45, 47, 46, 58, 46, 43, 26, 11, 14, 13),
    (640, 169, 15, 165, 163, 162, 161, 17, 23, 28, 33, 35, 35, 34, 58, 34, 33, 20, 9, 24, 23),
    (650, 129, 9, 126, 124, 124, 123, 12, 15, 17, 17, 17, 17, 16, 59, 15, 14, 10, 6, 29, 28),
)
ROOF = (0.54, 0.78, 0.91)
SIDE = (0.06, 0.2, 0.36, 0.53, 0.7, 0.86)
JAW = (0.3, 0.62, 0.92)
# The snout closes on the middle plane: x and z of every column.
SNOUT = (
    (653, 118), (654, 114), (655, 111), (656, 108), (656, 105), (657, 102), (657, 97), (658, 89), (658, 81), (658, 73),
    (657, 66), (655, 60), (646, 59), (651, 56), (650, 48), (647, 39), (641, 32), (634, 29), (628, 27), (622, 14),
)  # fmt: skip
CONDYLE = (15, 196)  # the joint with the neck
SNOUT_DOWN = radians(2.5)  # the tooth row dips forward
COLUMNS = 19  # points of a half cut from the middle of the back to the middle of the belly, less one
EYEBALL = ((162, 78, 251), 27.5)

# The thigh above the hip joint, in the way of LEG_FLESH: it runs out under the hip blade.
HIP_FLESH = ((-0.36, 0.16, 0.18, 0.06, 0.02), (-0.24, 0.23, 0.25, 0.09, 0.09), (-0.12, 0.262, 0.282, 0.11, 0.155))
# The left arm: joints from the hip joints and the ground, then the flesh around upper arm, forearm and palm.
ARM = ((1.31, 0.185, 1.423), (1.082, 0.255, 1.292), (1.191, 0.235, 1.07), (1.213, 0.233, 0.962))
ARM_FLESH = (
    (
        (-0.4, 0.05, 0.05, 0.03, 0.01),
        (-0.2, 0.082, 0.082, 0.05, 0.048),
        (0.0, 0.09, 0.088, 0.055, 0.07),
        (0.25, 0.088, 0.084, 0.056, 0.066),
        (0.5, 0.073, 0.07, 0.05, 0.056),
        (0.75, 0.06, 0.062, 0.046, 0.051),
        (1.0, 0.06, 0.064, 0.05, 0.054),
    ),
    (
        (0.0, 0.06, 0.064, 0.05, 0.054),
        (0.25, 0.062, 0.062, 0.047, 0.05),
        (0.5, 0.056, 0.058, 0.042, 0.045),
        (0.75, 0.05, 0.05, 0.039, 0.042),
        (1.0, 0.046, 0.046, 0.034, 0.036),
    ),
    (
        (0.0, 0.046, 0.046, 0.034, 0.036),
        (0.35, 0.056, 0.052, 0.027, 0.029),
        (0.7, 0.062, 0.056, 0.026, 0.028),
        (1.0, 0.05, 0.05, 0.022, 0.024),
    ),
)
# Fingers: joints with half width across the finger and half height in the plane of its bend, then the claw: tip of the
# horn, half depth at the root and in the middle, half width in the middle.
FINGERS = {
    1: (
        ((1.238, 0.235, 1.016), 0.028, 0.032),
        ((1.272, 0.221, 0.967), 0.022, 0.026),
        ((1.305, 0.206, 0.919), 0.022, 0.026),
        ((1.353, 0.082, 0.851), 0.035, 0.018, 0.0085),
    ),
    2: (
        ((1.219, 0.235, 0.948), 0.027, 0.03),
        ((1.231, 0.225, 0.903), 0.019, 0.023),
        ((1.243, 0.215, 0.858), 0.022, 0.025),
        ((1.253, 0.195, 0.82), 0.0185, 0.021),
        ((1.263, 0.174, 0.783), 0.02, 0.023),
        ((1.274, 0.066, 0.74), 0.0285, 0.0145, 0.007),
    ),
    3: (
        ((1.186, 0.235, 0.957), 0.018, 0.02),
        ((1.189, 0.225, 0.912), 0.014, 0.016),
        ((1.19, 0.211, 0.879), 0.012, 0.014),
        ((1.192, 0.183, 0.843), 0.011, 0.013),
        ((1.193, 0.105, 0.818), 0.018, 0.0095, 0.005),
    ),
}
# Toes along the line of TOES: way from its start in meters, half width, height of the back and of the sole above the
# ground.  The pads lie under the joints; the creases between them do not touch the ground.
TOE_CUTS = {
    2: (
        (-0.117, 0.042, 0.115, 0.035),
        (-0.082, 0.046, 0.117, 0.024),
        (-0.042, 0.035, 0.097, 0.01),
        (0.0, 0.0295, 0.077, 0.001),
        (0.039, 0.0275, 0.071, 0.007),
        (0.083, 0.0325, 0.064, 0.001),
        (0.12, 0.028, 0.05, 0.002),
        (0.141, 0.016, 0.032, 0.006),
    ),
    3: (
        (-0.12, 0.042, 0.1, 0.034),
        (-0.085, 0.047, 0.111, 0.02),
        (-0.047, 0.036, 0.097, 0.01),
        (0.0, 0.0325, 0.082, 0.001),
        (0.042, 0.0305, 0.076, 0.007),
        (0.085, 0.036, 0.071, 0.001),
        (0.123, 0.031, 0.066, 0.007),
        (0.17, 0.038, 0.058, 0.001),
        (0.206, 0.031, 0.044, 0.002),
        (0.226, 0.017, 0.028, 0.006),
    ),
    4: (
        (-0.07, 0.04, 0.1, 0.024),
        (-0.04, 0.041, 0.107, 0.012),
        (0.0, 0.0325, 0.085, 0.001),
        (0.027, 0.0295, 0.078, 0.007),
        (0.056, 0.0325, 0.071, 0.001),
        (0.086, 0.0285, 0.066, 0.007),
        (0.12, 0.03, 0.058, 0.001),
        (0.143, 0.024, 0.043, 0.002),
        (0.157, 0.013, 0.027, 0.006),
    ),
}
# Horn of the toes: tip from the base of the middle toe, share of the way from the claw joint, half width, top, bottom.
TOE_CLAWS = {
    2: ((0.299, -0.153), 0.126, 0.0185),
    3: ((0.386, 0.030), 0.123, 0.0185),
    4: ((0.266, 0.174), 0.094, 0.0165),
}


def unit(v):
    n = sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


def along(start, *steps):
    """The place reached from a start by steps of (length, direction)."""
    return tuple(p + sum(length * way[i] for length, way in steps) for i, p in enumerate(start))


def smooth(t):
    """From 0 to 1 without a kink at either end."""
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def bend(value, power):
    """A cosine or sine of a rounded box: 2 gives an ellipse, more a squarer cut."""
    return abs(value) ** (2 / power) * (1 if value > 0 else -1)


def between(rows, x):
    """A smooth value for every column of a table at place x, the first column; it never overshoots the rows."""
    i = max(0, min(len(rows) - 2, bisect_right(rows, x, key=lambda row: row[0]) - 1))
    a, b = rows[i], rows[i + 1]
    span = b[0] - a[0]
    t = max(0.0, min(1.0, (x - a[0]) / span))
    values = [x]
    for k in range(1, len(a)):
        change = b[k] - a[k]
        slopes = []
        for m in (i, i + 1):
            slope = change / span
            if 0 < m < len(rows) - 1:
                h0, h1 = rows[m][0] - rows[m - 1][0], rows[m + 1][0] - rows[m][0]
                d0, d1 = (rows[m][k] - rows[m - 1][k]) / h0, (rows[m + 1][k] - rows[m][k]) / h1
                slope = 3 * (h0 + h1) / ((2 * h1 + h0) / d0 + (h1 + 2 * h0) / d1) if d0 * d1 > 0 else 0.0
            slopes.append(slope * span)
        p, q = slopes
        values.append(a[k] + t * (p + t * (3 * change - 2 * p - q + t * (p + q - 2 * change))))
    return values


# ------------------------------------------------------------------------------------------------------------- pigment

SAND, OLIVE, DARK = (209, 178, 131), (114, 102, 70), (67, 64, 49)
# Places along the body in meters from the hip joints, and where they lie in the picture: the head gets a quarter of it.
CHART = ((-4.95, 0.002), (-0.6, 0.39), (2.15, 0.76), (2.9, 0.998))


def chart(value, known):
    """Read CHART from place to picture (known 0) or from picture to place (known 1)."""
    i = max(0, min(len(CHART) - 2, bisect_right(CHART, value, key=lambda row: row[known]) - 1))
    a, b = CHART[i], CHART[i + 1]
    return a[1 - known] + (value - a[known]) * (b[1 - known] - a[1 - known]) / (b[known] - a[known])


def place(x, column):
    """Texture coordinates of a place along the body; the column counts from the back (0) to the belly (1)."""
    return chart(x, 0), 0.02 + 0.96 * column


def pigment(x, column):
    """How olive and how dark the hide is at a place along the body, both from 0 to 1."""
    theta = pi * (0.5 - column)
    h = sin(theta)
    u = x / 2.65 + 0.41
    mottling = sin(u * TAU * 9 + 2 * cos(theta * 4)) * 0.5 + cos(u * TAU * 21 + 4 * sin(theta * 3)) * 0.3
    wave = cos(TAU * 5 * u + 1.6 * sin(theta * 2) + 0.44 * sin(TAU * 3 * u)) + 0.26 * sin(TAU * 11 * u - 3 * theta)
    olive = (h + 0.49) / 1.24
    dark = 0.68 * max(0.0, min(1.0, (wave - 0.19) * 1.45)) * max(0.0, min(1.0, (h + 0.29 + 0.1 * mottling) * 1.55))
    if x > 2.45 and 11.6 < column * COLUMNS < 12.4:
        dark = 1.0
    return max(0.0, min(1.0, olive + 0.06 * mottling)), dark


def write_hide(file):
    """Paint the hide: fine grain above a countershaded, barred flank, in 16 steps of olive times 16 of dark."""
    width, height = 2048, 256
    columns = [chart((col + 0.5) / width, 1) for col in range(width)]
    pixels = bytearray()
    for row in range(height):
        pixels.append(0)  # PNG filter None
        column = max(0.0, min(1.0, ((row + 0.5) / height - 0.02) / 0.96))
        for col, x in enumerate(columns):
            olive, dark = pigment(x, column)
            grain = (col * 374761393 + row * 668265263) & 0xFFFFFFFF
            grain = ((grain ^ (grain >> 13)) * 1274126177) & 0xFFFFFFFF
            step = min(15, int(olive * 15 + (grain >> 24) / 256))
            pixels.append(16 * step + min(15, int(dark * 15 + (grain >> 16 & 255) / 256)))
    palette = bytes(
        round(c) for step in range(16) for dark in range(16) for c in mix(mix(SAND, OLIVE, step / 15), DARK, dark / 15)
    )

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0)
    body = chunk(b"IHDR", header) + chunk(b"PLTE", palette) + chunk(b"IDAT", zlib.compress(pixels, 9))
    file.write_bytes(b"\x89PNG\r\n\x1a\n" + body + chunk(b"IEND", b""))


# ---------------------------------------------------------------------------------------------------------------- nets


def numbers(values, digits=4):
    """Short decimal numbers: no zero before the point and none at the end."""
    texts = []
    for value in values:
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else str(value)
        sign, text = ("-", text[1:]) if text.startswith("-") else ("", text)
        text = text[1:] if text.startswith("0.") else text
        texts.append(text if text == "0" else sign + text)
    return " ".join(texts)


class Net:
    """Points with their place in the picture of the hide and their share of each bone, and the triangles between them."""

    def __init__(self):
        self.points, self.places, self.bones, self.faces = [], [], [], []

    def row(self, points, places=None, bones=None):
        first = len(self.points)
        self.points += points
        self.places += places or [(0, 0)] * len(points)
        self.bones += [bones] * len(points) if isinstance(bones, dict) else bones
        return list(range(first, len(self.points)))

    def strip(self, a, b, skip=()):
        """Join two rows of points; the second may have more or fewer points than the first."""
        p = self.points
        if len(a) == len(b):
            for j in range(len(a) - 1):
                if j in skip:
                    continue
                corners = a[j], b[j], b[j + 1], a[j + 1]
                one, two = [sum(d * d for d in minus(p[corners[k]], p[corners[k + 2]])) for k in (0, 1)]
                k = 0 if one < two else 1  # Cut along the shorter diagonal.
                c = corners[k:] + corners[:k]
                self.faces += [c[:3], (c[0], c[2], c[3])]
            return
        i = j = 0
        while i < len(a) - 1 or j < len(b) - 1:
            if j == len(b) - 1 or (i < len(a) - 1 and (i + 1) * (len(b) - 1) <= (j + 1) * (len(a) - 1)):
                self.faces.append((a[i], b[j], a[i + 1]))
                i += 1
            else:
                self.faces.append((a[i], b[j], b[j + 1]))
                j += 1

    def loft(self, rows):
        """Join closed rings in turn; a single point closes an end."""
        for a, b in zip(rows, rows[1:]):
            self.strip(a + a[:1] if len(a) > 1 else a, b + b[:1] if len(b) > 1 else b)

    def mirrored(self, whole=False):
        """The right half as a net of its own, or both halves as one net that shares the middle line."""
        net = Net()
        if whole:
            net.points, net.places, net.bones = list(self.points), list(self.places), list(self.bones)
            net.faces = list(self.faces)
        twin = {}
        for i, (x, y, z) in enumerate(self.points):
            if whole and abs(y) < 1e-9:
                twin[i] = i
                continue
            bones = {("r" + name[1:] if name.startswith("l_") else name): part for name, part in self.bones[i].items()}
            twin[i] = net.row([(x, -y, z)], [self.places[i]], bones)[0]
        net.faces += [(twin[a], twin[c], twin[b]) for a, b, c in self.faces]
        return net

    def write(self, asset, name, material, origins):
        used = {}
        for face in self.faces:
            for i in face:
                used.setdefault(i, len(used))
        skin = SubElement(asset, "skin", name=name, material=material, group="2")
        skin.set("vertex", numbers(v for i in used for v in self.points[i]))
        skin.set("face", " ".join(str(used[i]) for face in self.faces for i in face))
        if material == "dermis":
            skin.set("texcoord", numbers(v for i in used for v in self.places[i]))
        parts = {}
        for i, k in used.items():
            for bone, part in self.bones[i].items():
                if part > 0.0005:
                    parts.setdefault(bone, []).append((k, part))
        for bone, items in parts.items():
            SubElement(
                skin,
                "bone",
                body=bone,
                bindpos=numbers(origins[bone], 6),
                bindquat="1 0 0 0",
                vertid=" ".join(str(k) for k, _ in items),
                vertweight=numbers((part for _, part in items), 3),
            )


# --------------------------------------------------------------------------------------------------------------- limbs


class Limb:
    """A chain of joints with flesh around it: front, rear, inner and outer reach at shares of every bone."""

    def __init__(self, joints, flesh, turns):
        self.joints, self.flesh, self.turns = joints, flesh, turns
        self.lengths = [sqrt(sum(d * d for d in minus(b, a))) for a, b in zip(joints, joints[1:])]
        self.axes = [unit(minus(b, a)) for a, b in zip(joints, joints[1:])]

    def frame(self, bone, share):
        """Middle, front and outer direction of a cut; the cuts turn evenly over a stretch around each joint."""
        axis = self.axes[bone]
        way = share * self.lengths[bone]
        if bone + 1 < len(self.axes):
            t = 0.5 - (self.lengths[bone] - way) / (2 * self.turns[bone])
            axis = mix(axis, self.axes[bone + 1], max(0.0, t))
        if bone:
            t = 0.5 - way / (2 * self.turns[bone - 1])
            axis = mix(axis, self.axes[bone - 1], max(0.0, t))
        axis = unit(axis)
        front = unit((-axis[2], 0, axis[0]))
        return mix(self.joints[bone], self.joints[bone + 1], share), front, cross(front, axis)

    def ring(self, bone, share, count, grow=0.0):
        """Points of a cut from the outer side over the rear, each with its reach forward and its outward share."""
        middle, front, outer = self.frame(bone, share)
        _, ahead, behind, inside, outside = between(self.flesh[bone], share)
        points, sides = [], []
        for j in range(count):
            c, s = bend(cos(TAU * j / count), LEG_SQUARENESS), -bend(sin(TAU * j / count), LEG_SQUARENESS)
            forward = s * ((ahead if s > 0 else behind) + grow)
            points.append(along(middle, (c * ((outside if c > 0 else inside) + grow), outer), (forward, front)))
            sides.append((forward, c))
        return points, sides

    def cover(self, x, z):
        """The outer side of the first bone in side view: y there, share of the bone, reach forward, outward share."""
        (sx, sy, sz), axis, length = self.joints[0], self.axes[0], self.lengths[0]
        flat = hypot(axis[0], axis[2])
        forward = ((x - sx) * -axis[2] + (z - sz) * axis[0]) / flat
        level = share = ((x - sx) * axis[0] + (z - sz) * axis[2]) / (flat * flat * length)
        for _ in range(3):  # The cuts lean, so a wide place lies a little further up in side view.
            _, front, rear, _, outer = between(self.flesh[0], share)
            aside = abs(forward) / (front if forward > 0 else rear)
            out = (1 - min(1.0, aside) ** LEG_SQUARENESS) ** (1 / LEG_SQUARENESS)
            share = level + out * outer * axis[1] / (flat * length)
        return sy + share * length * axis[1] + out * outer * flat - 0.4 * max(0.0, aside - 1), share, forward, out


def swell(y, over, blend):
    """The larger of two half widths with a rounded step between them, and how much the second one counts."""
    t = max(0.0, min(1.0, 0.5 + 0.5 * (over - y) / blend))
    return y + (over - y) * t + blend * t * (1 - t), t


# ------------------------------------------------------------------------------------------------------------ the hide


class Surface:
    def __init__(self, asset, bodies, directory):
        self.asset, self.bodies = asset, bodies
        self.origins = {}

        def record_origin(node, parent=(0, 0, 0)):
            pos = tuple(a + float(b) for a, b in zip(parent, node.get("pos", "0 0 0").split()))
            self.origins[node.get("name")] = pos
            for child in node.findall("body"):
                record_origin(child, pos)

        record_origin(bodies["pelvis"])
        texture_dir = directory / "textures"
        texture_dir.mkdir(exist_ok=True)
        write_hide(texture_dir / "hide.png")
        SubElement(asset, "texture", name="scale_field", type="2d", file="textures/hide.png")
        SubElement(asset, "material", name="dermis", texture="scale_field", specular=".12", shininess=".18")
        colors = {
            "fold": (0.35, 0.311, 0.222),
            "orbit": (0.37, 0.324, 0.225),
            "iris": (0.57, 0.403, 0.187),
            "pupil": (0.052, 0.046, 0.034),
            "nostril": (0.208, 0.168, 0.115),
            "sole": (0.47, 0.373, 0.266),
            "toe": (0.55, 0.462, 0.323),
            "claw": (0.302, 0.252, 0.181),
        }
        for name, c in colors.items():
            rgba = " ".join(f"{v:.3f}" for v in (*c, 1))
            SubElement(asset, "material", name=name, rgba=rgba, specular=".16", shininess=".18")
        o = self.origins
        self.leg = Limb(
            (o["l_thigh"], o["l_shin"], o["l_metatarsus"], o["l_foot"]),
            (HIP_FLESH + LEG_FLESH["thigh"], LEG_FLESH["shank"], LEG_FLESH["metatarsus"]),
            (0.11, 0.06),
        )
        self.arm = Limb(ARM, ARM_FLESH, (0.06, 0.03))

    def both(self, net, name, material):
        net.write(self.asset, "l_" + name, material, self.origins)
        net.mirrored().write(self.asset, "r_" + name, material, self.origins)

    def oval(self, body, name, material, pos, size, **attrs):
        for side, sign in (("l", 1), ("r", -1)):
            turn = {k: numbers((v[0], v[1] * sign, v[2]), 5) for k, v in attrs.items()}
            SubElement(
                self.bodies[body.replace("l_", side + "_")],
                "geom",
                name=f"{side}_{name}",
                type="ellipsoid",
                material=material,
                pos=numbers((pos[0], pos[1] * sign, pos[2]), 5),
                size=numbers(size, 5),
                **{"class": "hide"},
                **turn,
            )

    def leg_bones(self, way):
        """Shares of the bones of the left leg at a way down from the hip joint."""
        thigh, shank, foot = self.leg.lengths
        hip = smooth((way + 0.1) / 0.45)
        knee = smooth(0.5 + (way - thigh) / 0.26)
        ankle = smooth(0.5 + (way - thigh - shank) / 0.14)
        toes = smooth(0.5 + (way - thigh - shank - foot) / 0.1)
        return {
            "pelvis": 1 - hip,
            "l_thigh": hip * (1 - knee),
            "l_shin": knee * (1 - ankle),
            "l_metatarsus": ankle * (1 - toes),
            "l_foot": toes,
        }

    def leg_place(self, way, forward, out):
        """The bars of the flank run on over the leg and turn across it; the inner side is pale."""
        x = 0.395 * way + 0.92 * forward * (1 - 0.65 * smooth((way - 0.1) / 0.6)) + 0.9 * max(0.0, way - 0.1)
        fade = smooth((way - 1.0) / 0.35)
        x += (1.3 - x) * fade
        return place(x, (0.36 + 0.2 * (1 - out)) * (1 - fade) + 0.4 * fade)

    def arm_place(self, way, forward, out):
        return place(1.31 - 0.87 * way + 0.5 * forward * (1 - 0.6 * smooth((way - 0.1) / 0.2)), 0.38 + 0.17 * (1 - out))

    def trunk_row(self, net, x, levels):
        """One half cut of the body, with the swellings over thigh and upper arm."""
        station = between(STATIONS, x)
        _, back, belly, _, middle = station
        base = smooth(0.5 + (x - self.origins["tail_base"][0]) / 0.7)
        tip = smooth(0.5 + (x - self.origins["tail_distal"][0]) / 0.6)
        points, places, bones = [], [], []
        for j, level in enumerate(levels):
            z = middle + level * (back - middle if level > 0 else middle - belly)
            y = half_width(station, level) if abs(level) < 1 else 0.0
            spot, leg = place(x, j / (len(levels) - 1)), 0.0
            if 0 < j < len(levels) - 1 and -0.7 < x < 0.7:
                over, share, forward, out = self.leg.cover(x, z)
                over = y - 0.06 + (over - y + 0.06) * (1 - smooth((share - 0.3) / 0.32))
                y, part = swell(y, over, 0.06)
                way = share * self.leg.lengths[0]
                leg = part * smooth((way + 0.1) / 0.45)
                spot = mix(spot, self.leg_place(way, forward, out), part)
            if 0 < j < len(levels) - 1 and 0.9 < x < 1.6:
                over, share, forward, out = self.arm.cover(x, z)
                over = y - 0.03 + (over - y + 0.03) * (1 - smooth((share - 0.3) / 0.4))
                y, part = swell(y, over, 0.03)
                spot = mix(spot, self.arm_place(share * self.arm.lengths[0], forward, out), part)
            points.append((x, y, z))
            places.append(spot)
            bones.append(
                {
                    "l_thigh": leg,
                    "pelvis": base * (1 - leg),
                    "tail_base": (tip - base) * (1 - leg),
                    "tail_distal": (1 - tip) * (1 - leg),
                }
            )
        return net.row(points, places, bones)

    def head_point(self, x, y, z):
        """From the frame of the head in millimeters to the world."""
        ox, _, oz = self.origins["head"]
        dx, dz = (x - CONDYLE[0]) / 1000, (z - CONDYLE[1]) / 1000
        c, s = cos(SNOUT_DOWN), sin(SNOUT_DOWN)
        return ox + dx * c + dz * s, y / 1000, oz - dx * s + dz * c

    def body_hide(self):
        net = Net()

        def levels(count):
            return [bend(cos(pi * j / count), SQUARENESS) for j in range(count + 1)]

        ox, _, oz = self.origins["tail_distal"]
        tip = (ox + TAIL_TIP[0], 0, oz + TAIL_TIP[2])
        rows = [net.row([tip], [place(tip[0], 0.5)], {"tail_distal": 1.0})]
        rows += [self.trunk_row(net, x, levels(7)) for x in (-4.88, -4.72, -4.4, -4.0, -3.6, -3.2, -2.85, -2.5)]
        rows += [self.trunk_row(net, x, levels(11)) for x in (-2.2, -1.95, -1.7, -1.45, -1.2, -1.0, -0.82)]
        trunk = levels(COLUMNS)
        heads = [self.skull_row(net, row) for row in SKULL_CUTS]
        _, back, belly, _, middle = STATIONS[-1]
        first = [net.points[i][2] for i in heads[0]]
        top, low = first[0], first[-1]
        nape = [(z - middle) / (top - middle) if z > middle else (z - middle) / (middle - low) for z in first]
        for x in (
            *(
                -0.66,
                -0.53,
                -0.42,
                -0.32,
                -0.23,
                -0.14,
                -0.05,
                0.04,
                0.13,
                0.22,
                0.31,
                0.4,
                0.49,
                0.58,
                0.68,
                0.78,
                0.88,
            ),
            *(0.98, 1.07, 1.15, 1.23, 1.31, 1.39, 1.47, 1.55, 1.64, 1.73, 1.82, 1.91, 2.0, 2.07, 2.13),
        ):
            t = smooth((x - 1.55) / 0.6)
            rows.append(self.trunk_row(net, x, mix(trunk, nape, t)))
        rows += heads
        for a, b in zip(rows, rows[1:]):
            net.strip(a, b)
        front = [self.head_point(x, 0, z) for x, z in SNOUT]
        net.strip(rows[-1], net.row(front, [place(2.9, j / COLUMNS) for j in range(COLUMNS + 1)], {"pelvis": 1.0}))
        net.mirrored(whole=True).write(self.asset, "axial_hide", "dermis", self.origins)

    def skull_row(self, net, cut):
        """One half cut of the head: roof, side, lips with the mouth line between them, lower jaw and throat."""
        x, top, edge = cut[:3]
        rim = cut[6]
        lip_y, lip_z = cut[13:15]
        low_y, low_z, throat = cut[18:]
        shut = 1 - smooth((x - 246) / 30)
        front = smooth((x - 590) / 60)
        points = [(x, 0, top), *((x, f * edge, z) for f, z in zip(ROOF, cut[3:6])), (x, edge, rim)]
        points += [(x, y, rim + (lip_z - rim) * f) for f, y in zip(SIDE, cut[7:13])]
        jaw = [(x - 6 * front, y, lip_z + (low_z - lip_z) * f) for f, y in zip(JAW, cut[15:18])]
        lip = (x, lip_y, lip_z + 1.5 * (1 - shut))
        gap = (x - 9 * front, max(0.0, lip_y - 9), lip_z)
        lower = (x - 6 * front, lip_y - 2, lip_z - 3)
        points += [lip, mix(gap, mix(lip, jaw[0], 0.3), shut), mix(lower, mix(lip, jaw[0], 0.65), shut), *jaw]
        points += [
            (x - 6 * front, low_y, low_z),
            (x - 6 * front, low_y * 0.55, 0.4 * low_z + 0.6 * throat),
            (x - 6 * front, 0, throat),
        ]
        places = [place(2.23 + x / 1000, j / COLUMNS) for j in range(COLUMNS + 1)]
        return net.row([self.head_point(*p) for p in points], places, {"pelvis": 1.0})

    def legs(self):
        net = Net()
        thigh, shank, foot = self.leg.lengths
        rows = []
        cuts = [(0, s, 20) for s in (-0.1, 0.02, 0.13, 0.24, 0.35, 0.46, 0.57, 0.67, 0.77, 0.86, 0.94)]
        cuts += [(1, s, 20) for s in (0.0, 0.07, 0.14, 0.22, 0.31, 0.4, 0.5)]
        cuts += [(1, s, 16) for s in (0.6, 0.7, 0.8, 0.88, 0.95)]
        cuts += [(2, s, 16) for s in (0.02, 0.12, 0.25, 0.42, 0.58, 0.72, 0.84, 0.94)]
        for bone, share, count in cuts:
            way = share * self.leg.lengths[bone] + sum(self.leg.lengths[:bone])
            grow = -0.012 * (1 - smooth((way - 0.06) / 0.2))
            points, sides = self.leg.ring(bone, share, count, grow)
            rows.append(net.row(points, [self.leg_place(way, *side) for side in sides], self.leg_bones(way)))
        top = self.leg.frame(0, -0.13)[0]
        rows.insert(0, net.row([top], [self.leg_place(0, 0, 1)], self.leg_bones(-0.1)))
        bx, by, bz = self.origins["l_foot"]
        # The block over the bases of the toes; the pads under the toes and the heel carry the weight.
        for dx, z, ahead, behind, inside, outside in (
            (0.0, 0.066, 0.06, 0.074, 0.118, 0.118),
            (-0.004, 0.044, 0.062, 0.078, 0.11, 0.12),
            (-0.006, 0.024, 0.05, 0.07, 0.092, 0.112),
        ):
            points = []
            for j in range(16):
                c, s = bend(cos(TAU * j / 16), 2.4), -bend(sin(TAU * j / 16), 2.4)
                points.append((bx + dx + s * (ahead if s > 0 else behind), by + c * (outside if c > 0 else inside), z))
            way = thigh + shank + foot + bz - z
            rows.append(net.row(points, [self.leg_place(way, 0, 0.5)] * 16, self.leg_bones(way)))
        rows.append(net.row([(bx - 0.01, by + 0.01, 0.014)], [self.leg_place(1.8, 0, 0)], {"l_foot": 1.0}))
        net.loft(rows)
        self.both(net, "hindlimb_hide", "dermis")
        self.toes()

    def tube(self, rows, side, bones, count, power=2.0):
        """A closed loft around a curved line: middle, half width along side, reach up and down; ends are points."""
        net = Net()
        rings = []
        for i, (middle, half, up, down) in enumerate(rows):
            axis = unit(minus(rows[min(i + 1, len(rows) - 1)][0], rows[max(i - 1, 0)][0]))
            if not half:
                rings.append(net.row([middle], None, bones))
                continue
            rise = unit(cross(side, axis))
            across = cross(axis, rise)
            points = []
            for j in range(count):
                c, s = bend(cos(TAU * j / count), power), -bend(sin(TAU * j / count), power)
                points.append(along(middle, (c * half, across), (s * (up if s > 0 else down), rise)))
            rings.append(net.row(points, None, bones))
        net.loft(rings)
        return net

    def toes(self):
        bx, by, bz = self.origins["l_foot"]
        for toe, (start, end, _) in TOES.items():
            way = unit(minus(end, start))
            side = (-way[1], way[0], 0.0)
            rows = []
            for d, half, top, bottom in TOE_CUTS[toe]:
                z = bottom + 0.42 * (top - bottom)
                rows.append(((bx + start[0] + d * way[0], by + start[1] + d * way[1], z), half, top - z, z - bottom))
            for i, step in ((0, -0.012), (-1, 0.007)):
                (x, y, z), *_ = rows[i]
                cap = ((x + step * way[0], y + step * way[1], z), 0, 0, 0)
                rows.insert(0, cap) if i == 0 else rows.append(cap)
            self.both(self.tube(rows, side, {"l_foot": 1.0}, 12, 2.2), f"digit_{toe}", "toe")
            (tx, ty), length, half = TOE_CLAWS[toe]
            way = unit(minus((tx, ty), end))
            rows = []
            for share, wide, top, bottom in (
                (1.12, 0.8, 0.054, 0.02),
                (1.0, 1.0, 0.058, 0.014),
                (0.75, 0.95, 0.056, 0.009),
                (0.5, 0.8, 0.046, 0.006),
                (0.27, 0.6, 0.033, 0.004),
                (0.09, 0.36, 0.019, 0.0025),
            ):
                z = bottom + 0.35 * (top - bottom)
                back = share * length
                rows.append(((bx + tx - back * way[0], by + ty - back * way[1], z), half * wide, top - z, z - bottom))
            rows.insert(0, (along(rows[0][0], (-0.01, (*way, 0))), 0, 0, 0))
            rows.append(((bx + tx, by + ty, 0.007), 0, 0, 0))
            self.both(self.tube(rows, (-way[1], way[0], 0.0), {"l_foot": 1.0}, 10), f"ungual_{toe}", "claw")
        center, half = HEEL_PAD
        self.oval("l_foot", "plantar_hide", "sole", center, half)
        # The first toe hangs free on the inner rear side of the metatarsus.
        ax, ay, az = self.origins["l_metatarsus"]
        joints = [
            (ax + x, ay + y, az + z) for x, y, z in ((0.026, -0.112, -0.273), (-0.005, -0.138, -0.329), FIRST_TOE_TIP)
        ]
        base, claw, tip = joints
        way = unit(minus(claw, base))
        rows = [
            (along(base, (-0.045, way)), 0, 0, 0),
            (along(base, (-0.035, way)), 0.02, 0.021, 0.021),
            (base, 0.023, 0.024, 0.024),
            (mix(base, claw, 0.5), 0.019, 0.02, 0.021),
            (claw, 0.018, 0.019, 0.02),
            (along(claw, (0.013, way)), 0.012, 0.012, 0.013),
            (along(claw, (0.018, way)), 0, 0, 0),
        ]
        side = unit(cross(way, (0.5, 0.6, 0.6)))
        self.both(self.tube(rows, side, {"l_metatarsus": 1.0}, 10), "hallux_hide", "toe")
        way = unit(minus(tip, claw))
        end = along(tip, (0.009, way))
        rows = [
            (along(claw, (-0.012, way)), 0, 0, 0),
            (along(claw, (-0.004, way)), 0.0125, 0.0165, 0.015),
            (mix(claw, end, 0.25), 0.012, 0.0165, 0.013),
            (mix(claw, end, 0.55), 0.009, 0.0125, 0.0075),
            (mix(claw, end, 0.82), 0.0048, 0.0065, 0.003),
            (end, 0, 0, 0),
        ]
        self.both(self.tube(rows, side, {"l_metatarsus": 1.0}, 8), "hallux_claw", "claw")

    def arms(self):
        net = Net()
        rows = []
        cuts = [(0, s) for s in (-0.12, 0.06, 0.24, 0.42, 0.6, 0.78, 0.93)] + [
            (1, s) for s in (0.06, 0.2, 0.36, 0.54, 0.72, 0.88)
        ]
        cuts += [(2, s) for s in (0.03, 0.25, 0.5, 0.75, 0.96)]
        for bone, share in cuts:
            way = share * self.arm.lengths[bone] + sum(self.arm.lengths[:bone])
            points, sides = self.arm.ring(bone, share, 14, -0.006 * (1 - smooth((way - 0.02) / 0.09)))
            rows.append(net.row(points, [self.arm_place(way, *side) for side in sides], {"pelvis": 1.0}))
        rows.insert(0, net.row([self.arm.frame(0, -0.2)[0]], [self.arm_place(0, 0, 1)], {"pelvis": 1.0}))
        rows.append(net.row([self.arm.frame(2, 1.1)[0]], [self.arm_place(0.6, 0, 0)], {"pelvis": 1.0}))
        net.loft(rows)
        self.both(net, "forelimb_hide", "dermis")
        for finger, (*joints, (tip, root, middle, wide)) in FINGERS.items():
            places = [p for p, *_ in joints]
            claw = places[-1]
            way = unit(minus(claw, places[-2]))
            chord = unit(minus(tip, claw))
            side = unit(cross(chord, way))
            rows = [(p, half, up, up) for p, half, up in joints]
            first = unit(minus(places[1], places[0]))
            rows.insert(
                0, (along(places[0], (-0.025, first)), joints[0][1] * 0.8, joints[0][2] * 0.8, joints[0][2] * 0.8)
            )
            rows.insert(0, (along(places[0], (-0.035, first)), 0, 0, 0))
            rows.append(
                (
                    along(claw, (0.5 * joints[-1][2], way)),
                    joints[-1][1] * 0.75,
                    joints[-1][2] * 0.75,
                    joints[-1][2] * 0.75,
                )
            )
            rows.append((along(claw, (0.8 * joints[-1][2], way)), 0, 0, 0))
            self.both(self.tube(rows, side, {"pelvis": 1.0}, 10), f"finger_{finger}", "toe")
            length = sqrt(sum(d * d for d in minus(tip, claw)))
            back = cross(side, chord)  # the outer side of the curve
            rows = []
            for share, rise, deep, half in (
                (-0.1, -0.02, 0.8, 1.15),
                (0.0, 0.03, 1.0, 1.3),
                (0.16, 0.1, 0.8, 1.2),
                (0.35, 0.15, 0.6, 1.1),
                (0.55, 0.15, 0.48, 0.95),
                (0.75, 0.105, 0.32, 0.65),
                (0.91, 0.045, 0.15, 0.35),
            ):
                deep = root * deep if deep > 0.6 else middle * deep / 0.52
                rows.append((along(claw, (share * length, chord), (rise * length, back)), half * wide, deep, deep))
            rows.insert(0, (along(claw, (-0.17 * length, chord), (-0.04 * length, back)), 0, 0, 0))
            rows.append((tip, 0, 0, 0))
            self.both(self.tube(rows, side, {"pelvis": 1.0}, 8), f"hand_claw_{finger}", "claw")

    def face(self):
        """Eyes, nostrils and ears: dark or shining bodies behind the openings of the hide."""
        ox, _, oz = self.origins["head"]

        def local(x, y, z):
            p = self.head_point(x, y, z)
            return p[0] - ox, p[1], p[2] - oz

        (x, y, z), radius = EYEBALL
        gaze = tuple(b - a for a, b in zip(local(0, 0, 0), local(cos(radians(72)), sin(radians(72)), 0.07)))
        gaze = unit(gaze)
        middle = local(x, y, z)
        ball = radius / 1000
        self.oval("head", "eyelid", "orbit", middle, (ball, ball, ball))
        for name, half, rise in (("eye", 0.016, 0.0006), ("pupil", 0.006, 0.001)):
            depth = sqrt(ball * ball - half * half)
            self.oval(
                "head",
                name,
                "iris" if name == "eye" else "pupil",
                along(middle, (depth, gaze)),
                (half, half, ball + rise - depth),
                zaxis=gaze,
            )
        self.oval("head", "naris", "nostril", local(607, 22, 168), (0.011, 0.004, 0.004), euler=(0, 0.52, 0))
        self.oval("head", "ear", "fold", local(-10, 126, 150), (0.007, 0.005, 0.01))

    def build(self):
        self.body_hide()
        self.legs()
        self.arms()
        self.face()


def add_surface(asset, bodies, directory: Path):
    Surface(asset, bodies, directory).build()
