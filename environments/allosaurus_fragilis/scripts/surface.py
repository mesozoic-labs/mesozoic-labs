"""Generate textured surface meshes in meters around a separately defined rigid plant.

Every part is a closed net of triangles through measured cuts.  One hide runs from the tail tip to the snout.  Legs and
arms are nets of their own that begin inside the trunk.  The hide of the trunk swells over the root of each limb, so that
limb and flank share one surface there, and both follow the same share of the moving bone.  Only the left half is written
down; the right half is its mirror image.  Pigmentation is an artistic choice.
"""

import struct
import zlib
from bisect import bisect_right
from math import acos, cos, exp, floor, hypot, pi, radians, sin, sqrt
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
    (188, 297, 93, 300, 309, 333, 339, 98, 96, 94, 92, 108, 129, 126, 25, 125, 115, 93, 55, -107, -102),
    (200, 296, 96, 301, 312, 337, 341, 101, 95, 94, 91, 106, 125, 122, 31, 121, 112, 90, 54, -106, -101),
    (214, 296, 96, 301, 312, 333, 338, 101, 94, 93, 93, 105, 120, 117, 38, 115, 107, 87, 52, -105, -101),
    (228, 295, 94, 300, 310, 326, 330, 98, 93, 93, 95, 103, 114, 111, 44, 109, 102, 83, 52, -103, -100),
    (243, 294, 92, 299, 308, 322, 326, 96, 90, 90, 94, 101, 108, 106, 52, 103, 96, 80, 52, -102, -101),
    (260, 294, 88, 298, 306, 314, 317, 92, 87, 86, 90, 97, 103, 100, 61, 97, 91, 76, 52, -101, -100),
    (278, 293, 83, 296, 302, 312, 315, 87, 81, 78, 82, 91, 98, 95, 72, 94, 88, 72, 55, -96, -97),
    (297, 292, 76, 294, 299, 305, 308, 79, 75, 74, 77, 85, 94, 92, 75, 90, 85, 69, 56, -89, -91),
    (318, 290, 69, 292, 296, 301, 304, 73, 70, 71, 74, 81, 91, 90, 74, 87, 82, 66, 53, -81, -83),
    (340, 289, 67, 290, 294, 296, 298, 66, 66, 67, 71, 80, 90, 89, 68, 86, 80, 64, 51, -72, -74),
    (370, 287, 63, 288, 291, 293, 295, 64, 64, 65, 69, 78, 88, 87, 61, 85, 79, 61, 49, -58, -59),
    (400, 285, 56, 286, 289, 291, 292, 57, 59, 62, 66, 75, 87, 86, 53, 84, 78, 59, 47, -46, -47),
    (430, 283, 44, 285, 288, 290, 292, 47, 53, 59, 63, 75, 86, 85, 46, 83, 77, 56, 44, -39, -40),
    (460, 279, 31, 282, 284, 284, 285, 37, 50, 61, 70, 78, 84, 83, 44, 81, 74, 52, 41, -35, -36),
    (490, 271, 26, 274, 275, 276, 276, 31, 42, 50, 65, 71, 81, 80, 45, 79, 72, 48, 37, -31, -32),
    (515, 263, 24, 266, 267, 268, 268, 27, 35, 43, 60, 70, 77, 76, 48, 75, 67, 46, 34, -27, -29),
    (540, 254, 24, 255, 255, 255, 255, 25, 30, 39, 51, 66, 72, 71, 53, 70, 64, 42, 30, -23, -24),
    (565, 245, 22, 243, 242, 241, 241, 23, 26, 34, 51, 62, 65, 64, 58, 64, 57, 37, 24, -19, -20),
    (585, 235, 18, 233, 232, 231, 231, 19, 21, 30, 49, 56, 61, 60, 59, 59, 51, 33, 18, -15, -16),
    (605, 223, 14, 221, 220, 219, 218, 15, 18, 29, 44, 52, 56, 55, 59, 54, 47, 30, 14, -7, -8),
    (625, 201, 12, 198, 196, 196, 195, 15, 20, 32, 40, 45, 47, 46, 58, 46, 43, 26, 11, 14, 13),
    (640, 169, 15, 165, 163, 162, 161, 17, 23, 28, 33, 35, 35, 34, 58, 34, 33, 20, 9, 24, 23),
    (650, 129, 9, 126, 124, 124, 123, 12, 15, 17, 17, 17, 17, 16, 59, 16, 15, 11, 6, 29, 28),
)
ROOF = (0.54, 0.78, 0.91)
SIDE = (0.06, 0.2, 0.36, 0.53, 0.7, 0.86)
JAW = (0.3, 0.62, 0.92)
# The snout closes on the middle plane: x and z of every column.
SNOUT = (
    (653, 118), (654, 114), (655, 111), (656, 108), (656, 105), (657, 102), (657, 97), (658, 89), (658, 81), (658, 73),
    (657, 66), (655, 60), (646, 59), (651, 56), (650, 48), (647, 39), (641, 32), (634, 29), (628, 27), (622, 14),
)  # fmt: skip
# Soft forms of the face that the cuts are too coarse for: place (x, z), reach along both, rise in millimeters.
FACE_FORMS = (
    (335, 212, 75, 48, -5.0),  # thin skin over the air space before the eye
    (225, 118, 70, 24, 3.5),  # cheek bone
    (95, 215, 45, 50, 4.0),  # jaw muscle behind the eye
    (80, -40, 70, 38, 4.0),  # jaw muscle at the rear of the lower jaw
    (552, 185, 32, 22, -2.5),  # behind the nostril
    (430, 6, 120, 15, -2.5),  # between lower lip and lower edge of the jaw
)
CONDYLE = (15, 196)  # the joint with the neck
SNOUT_DOWN = radians(2.5)  # the tooth row dips forward
COLUMNS = 19  # points of a half cut from the middle of the back to the middle of the belly, less one
# Eyeball (middle, radius); it looks 72 degrees outward and 4 degrees up.
EYEBALL = ((162, 78, 251), 27.5)
GAZE = (cos(radians(72)) * cos(radians(4)), sin(radians(72)) * cos(radians(4)), sin(radians(4)))
MOUTH_CORNER = 262
NOSTRIL = ((608, 169), (14, 6.5), radians(-30))  # place, half axes, slope of the long one
EAR = ((-10, 150), (8, 11), 0.0)

# Muscles that show through the skin, in millimeters: soft edge, then along the line x, z, half width and rise.
MUSCLES = (
    (
        60,
        ((235, 1800, 60, 2), (270, 1620, 70, 8), (295, 1420, 70, 10), (315, 1250, 55, 8), (330, 1130, 40, 3)),
    ),  # thigh
    (60, ((60, 1830, 105, 2), (100, 1600, 105, 5), (160, 1380, 90, 8), (220, 1200, 65, 6), (260, 1080, 42, 2))),
    (60, ((-230, 1660, 70, 2), (-150, 1470, 75, 7), (-40, 1320, 68, 9), (80, 1190, 52, 8), (160, 1090, 38, 3))),
    (90, ((-1750, 1620, 42, 1), (-1350, 1620, 72, 5), (-950, 1600, 98, 8), (-620, 1560, 112, 9), (-340, 1490, 100, 8))),
    (60, ((188, 1102, 52, 4), (100, 1021, 60, 8), (53, 929, 56, 9), (34, 832, 44, 6), (30, 745, 28, 2))),  # calf
    (60, ((314, 986, 40, 3), (246, 872, 44, 6), (170, 745, 37, 6), (96, 616, 27, 4), (40, 496, 18, 2))),  # shin
    (70, ((1400, 1470, 46, 3), (1310, 1385, 66, 8), (1190, 1315, 62, 7), (1050, 1265, 38, 2))),  # breast
    (55, ((1330, 1600, 42, 4), (1275, 1510, 58, 8), (1210, 1410, 54, 9), (1165, 1360, 34, 4))),  # shoulder
    (60, ((1260, 1625, 38, 3), (1100, 1655, 34, 5), (930, 1700, 38, 6), (790, 1735, 46, 3))),  # shoulder blade
    (60, ((2189, 1988, 40, 2), (2039, 1955, 46, 4), (1899, 1867, 50, 5), (1702, 1738, 54, 4), (1591, 1689, 56, 2))),
    (60, ((2159, 2198, 34, 2), (1960, 2157, 38, 4), (1771, 2038, 40, 5), (1614, 1935, 44, 4), (1517, 1905, 46, 2))),
)

# The thigh above the hip joint, in the way of LEG_FLESH: it runs out under the hip blade.
HIP_FLESH = (
    (-0.55, 0.12, 0.13, 0.03, -0.1),
    (-0.36, 0.16, 0.18, 0.06, 0.02),
    (-0.24, 0.23, 0.25, 0.09, 0.09),
    (-0.12, 0.262, 0.282, 0.11, 0.155),
)
# The left arm: joints from the hip joints and the ground, then the flesh around upper arm, forearm and palm.
ARM = ((1.31, 0.185, 1.423), (1.082, 0.255, 1.292), (1.191, 0.235, 1.07), (1.213, 0.233, 0.962))
ARM_FLESH = (
    (
        (-0.6, 0.05, 0.05, 0.03, -0.04),
        (-0.4, 0.06, 0.06, 0.04, 0.015),
        (-0.2, 0.082, 0.082, 0.05, 0.052),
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
        (0.3, 0.055, 0.052, 0.028, 0.029),
        (0.6, 0.06, 0.052, 0.027, 0.028),
        (0.85, 0.042, 0.044, 0.022, 0.024),
        (1.0, 0.03, 0.03, 0.016, 0.018),
    ),
)
# Fingers: joints and middles of the bones with half width across the finger and half height in the plane of its bend;
# then the claw: tip of the horn, half its depth at the root and in the middle, half its width.
FINGERS = {
    1: (
        ((1.238, 0.235, 1.016), 0.028, 0.032),
        ((1.272, 0.221, 0.967), 0.0215, 0.026),
        ((1.305, 0.206, 0.919), 0.022, 0.028),
        ((1.353, 0.082, 0.851), 0.033, 0.018, 0.0085),
    ),
    2: (
        ((1.219, 0.235, 0.948), 0.028, 0.03),
        ((1.231, 0.225, 0.903), 0.0195, 0.0225),
        ((1.243, 0.215, 0.858), 0.022, 0.025),
        ((1.253, 0.195, 0.82), 0.0185, 0.021),
        ((1.263, 0.174, 0.783), 0.02, 0.023),
        ((1.274, 0.066, 0.74), 0.027, 0.0145, 0.007),
    ),
    3: (
        ((1.186, 0.235, 0.957), 0.019, 0.022),
        ((1.189, 0.225, 0.912), 0.014, 0.016),
        ((1.19, 0.211, 0.879), 0.012, 0.014),
        ((1.192, 0.183, 0.843), 0.0115, 0.0135),
        ((1.193, 0.105, 0.818), 0.0165, 0.0095, 0.005),
    ),
}
# Toes along the line of TOES: way from its start in meters, half width, height of the back and of the sole above the
# ground.  The second row is the joint with the metatarsus.  Pads lie under the joints, creases between them.
TOE_CUTS = {
    2: (
        (-0.15, 0.032, 0.128, 0.06),
        (-0.117, 0.046, 0.14, 0.036),
        (-0.08, 0.044, 0.127, 0.022),
        (-0.042, 0.0345, 0.1, 0.009),
        (0.0, 0.03, 0.079, 0.001),
        (0.04, 0.0265, 0.071, 0.009),
        (0.08, 0.0325, 0.066, 0.001),
        (0.113, 0.029, 0.047, 0.001),
        (0.136, 0.019, 0.03, 0.005),
    ),
    3: (
        (-0.155, 0.034, 0.112, 0.05),
        (-0.115, 0.047, 0.127, 0.028),
        (-0.078, 0.044, 0.114, 0.018),
        (-0.042, 0.0355, 0.099, 0.009),
        (0.0, 0.033, 0.084, 0.001),
        (0.042, 0.029, 0.0755, 0.009),
        (0.085, 0.0365, 0.072, 0.001),
        (0.122, 0.0305, 0.066, 0.009),
        (0.16, 0.038, 0.062, 0.001),
        (0.198, 0.034, 0.044, 0.001),
        (0.224, 0.021, 0.029, 0.005),
    ),
    4: (
        (-0.108, 0.032, 0.126, 0.05),
        (-0.07, 0.043, 0.142, 0.03),
        (-0.035, 0.04, 0.117, 0.012),
        (0.0, 0.033, 0.087, 0.001),
        (0.028, 0.028, 0.078, 0.009),
        (0.056, 0.033, 0.072, 0.001),
        (0.087, 0.0275, 0.065, 0.009),
        (0.12, 0.031, 0.059, 0.001),
        (0.142, 0.027, 0.041, 0.001),
        (0.159, 0.017, 0.027, 0.005),
    ),
}
# Horn of the toes: tip from the base of the middle toe, length from the claw joint, half width at the root.
TOE_CLAWS = {2: ((0.299, -0.153), 0.126, 0.018), 3: ((0.386, 0.030), 0.123, 0.018), 4: ((0.266, 0.174), 0.094, 0.0155)}
# Its shape: share of the way back from the tip, width, height of the back and of the lower side.
TOE_CLAW_CUTS = (
    (1.0, 0.92, 0.054, 0.016),
    (0.82, 1.0, 0.0545, 0.011),
    (0.64, 0.92, 0.0505, 0.0075),
    (0.44, 0.78, 0.042, 0.005),
    (0.25, 0.58, 0.031, 0.0035),
    (0.1, 0.38, 0.0195, 0.0025),
)
# The first toe from the ankle: its joint with the metatarsus and the joint of its claw.
FIRST_TOE = ((0.026, -0.112, -0.273), (-0.005, -0.138, -0.329))


def unit(v):
    n = sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


def size(v):
    return sqrt(sum(x * x for x in v))


def along(start, *steps):
    """The place reached from a start by steps of (length, direction)."""
    return tuple(p + sum(length * way[i] for length, way in steps) for i, p in enumerate(start))


def clamp(t):
    return max(0.0, min(1.0, t))


def smooth(t):
    """From 0 to 1 without a kink at either end."""
    t = clamp(t)
    return t * t * (3 - 2 * t)


def bend(value, power):
    """A cosine or sine of a rounded box: 2 gives an ellipse, more a squarer cut."""
    return abs(value) ** (2 / power) * (1 if value > 0 else -1)


def between(rows, x):
    """A smooth value for every column of a table at place x, the first column; it never overshoots the rows."""
    i = max(0, min(len(rows) - 2, bisect_right(rows, x, key=lambda row: row[0]) - 1))
    a, b = rows[i], rows[i + 1]
    span = b[0] - a[0]
    t = clamp((x - a[0]) / span)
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


def relief(x, z):
    """How far muscles lift the skin of a side at a place in side view, in meters."""
    x, z, total = 1000 * x, 1000 * z, 0.0
    for blend, line in MUSCLES:
        best = None
        for a, b in zip(line, line[1:]):
            dx, dz = b[0] - a[0], b[1] - a[1]
            t = clamp(((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz))
            _, _, half, rise = mix(a, b, t)
            off = hypot(x - a[0] - t * dx, z - a[1] - t * dz) - half
            if best is None or off < best[0]:
                best = off, rise
        total += best[1] * (1 - smooth(0.5 + best[0] / blend))
    return total / 1000


# ------------------------------------------------------------------------------------------------------------- pigment

SAND, OLIVE, DARK = (209, 178, 131), (114, 102, 70), (67, 64, 49)
# Places along the body in meters from the hip joints, and where they lie in the picture: the head gets a quarter of it.
CHART = ((-4.95, 0.002), (-0.6, 0.39), (2.15, 0.76), (2.9, 0.998))
HEAD_PLACE = 2.23  # where the jaw joint lies on that line


def chart(value, known):
    """Read CHART from place to picture (known 0) or from picture to place (known 1)."""
    i = max(0, min(len(CHART) - 2, bisect_right(CHART, value, key=lambda row: row[known]) - 1))
    a, b = CHART[i], CHART[i + 1]
    return a[1 - known] + (value - a[known]) * (b[1 - known] - a[1 - known]) / (b[known] - a[known])


def place(x, column):
    """Texture coordinates of a place along the body; the column counts from the back (0) to the belly (1)."""
    return chart(x, 0), 0.02 + 0.96 * column


def chance(i, j):
    """A fixed random number from 0 to 1 for a pair of whole numbers."""
    n = (i * 374761393 + j * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return (n ^ (n >> 16)) / 0xFFFFFFFF


def cloud(x, y):
    """Soft random patches, one unit apart."""
    i, j = floor(x), floor(y)
    s, t = smooth(x - i), smooth(y - j)
    low = chance(i, j) * (1 - s) + chance(i + 1, j) * s
    return low * (1 - t) + (chance(i, j + 1) * (1 - s) + chance(i + 1, j + 1) * s) * t


def face_pigment(x, column):
    """The head: olive above and sand below, dark horn on the crest, a dark stripe through the eye, fine dark lips."""
    blotch = cloud(x / 26, column * 0.9)
    olive = 1 - smooth((column - 5.2 + 1.2 * blotch) / 6)
    horn = smooth((x - 150) / 25) * smooth((345 - x) / 90) * smooth((column - 1.6) / 1.2) * smooth((6.2 - column) / 1.2)
    lid = 1 - smooth((hypot((x - 163) / 27, (column - 6.05) / 0.62) - 0.85) / 0.55)
    stripe = (
        smooth((x + 110) / 60) * smooth((150 - x) / 25) * smooth(1.4 - abs(column - 6.6 + 0.004 * (150 - x)) / 0.75)
    )
    tear = smooth((x - 170) / 20) * smooth((330 - x) / 110) * smooth(1.35 - abs(column - 6.7 - 0.011 * (x - 170)) / 0.7)
    saddle = smooth((x - 415) / 45) * smooth((575 - x) / 60) * smooth((6.4 - column + 2 * blotch) / 2.4)
    lip = 0.32 * smooth(1.5 - abs(column - 10.9) / 0.8) * (0.4 + 0.6 * smooth(2 * cos(x / 2.9) + 0.5))
    line = smooth((x - MOUTH_CORNER) / 10) * smooth(3.6 - 6 * abs(column - 12))
    dark = max(0.62 * horn, 0.8 * lid, 0.5 * stripe, 0.42 * tear, 0.46 * saddle * (0.5 + blotch), lip, line)
    return olive, max(dark, 0.2 * smooth(3 * blotch - 1.5) * smooth((11 - column) / 4))


def body_pigment(x, column):
    """The body: a countershaded flank with dark bars."""
    theta = pi * (0.5 - column)
    h = sin(theta)
    u = x / 2.65 + 0.41
    mottling = sin(u * TAU * 9 + 2 * cos(theta * 4)) * 0.5 + cos(u * TAU * 21 + 4 * sin(theta * 3)) * 0.3
    wave = cos(TAU * 5 * u + 1.6 * sin(theta * 2) + 0.44 * sin(TAU * 3 * u)) + 0.26 * sin(TAU * 11 * u - 3 * theta)
    dark = 0.68 * clamp((wave - 0.19) * 1.45) * clamp((h + 0.29 + 0.1 * mottling) * 1.55)
    return (h + 0.49) / 1.24 + 0.06 * mottling, dark


def write_hide(file):
    """Paint the hide with fine grain, in 16 steps from sand to olive times 16 steps toward dark."""
    width, height = 2048, 256
    places = []
    for col in range(width):
        x = chart((col + 0.5) / width, 1)
        _, back, belly, half, _ = between(STATIONS, x)
        # Grains of 7 mm on the body and 4 mm on the head; the second number is how many go around half a cut.
        places.append(
            (
                x,
                floor(x / (0.004 if x > 2.15 else 0.007)),
                0.65 / 0.004 if x > 2.15 else 1.3 * (back - belly + half) / 0.007,
            )
        )
    pixels = bytearray()
    for row in range(height):
        pixels.append(0)  # PNG filter None
        column = clamp(((row + 0.5) / height - 0.02) / 0.96)
        for x, grain, around in places:
            head = smooth((x - 2.14) / 0.12)
            olive, dark = body_pigment(x, column) if head < 1 else (0, 0)
            if head:
                face = face_pigment(1000 * (x - HEAD_PLACE), column * COLUMNS)
                olive, dark = olive + (face[0] - olive) * head, dark + (face[1] - dark) * head
            speck = chance(grain, floor(column * around)) - 0.5
            step = clamp(olive + 0.13 * speck) * 15 + chance(grain + 7919, len(pixels))
            pixels.append(16 * min(15, int(step)) + min(15, int(clamp(dark + 0.1 * speck) * 15 + 0.5)))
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
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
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
                k = 0 if size(minus(p[corners[0]], p[corners[2]])) < size(minus(p[corners[1]], p[corners[3]])) else 1
                c = corners[k:] + corners[:k]  # Cut along the shorter diagonal.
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
        self.lengths = [size(minus(b, a)) for a, b in zip(joints, joints[1:])]
        self.axes = [unit(minus(b, a)) for a, b in zip(joints, joints[1:])]

    def way(self, bone, share):
        """Meters down the limb from its first joint."""
        return sum(self.lengths[:bone]) + share * self.lengths[bone]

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
        """Points of a cut from the outer side over the rear, each with its forward and its outward share."""
        middle, front, outer = self.frame(bone, share)
        _, ahead, behind, inside, outside = between(self.flesh[bone], share)
        points, sides = [], []
        for j in range(count):
            c, s = bend(cos(TAU * j / count), LEG_SQUARENESS), -bend(sin(TAU * j / count), LEG_SQUARENESS)
            forward = s * ((ahead if s > 0 else behind) + grow)
            points.append(along(middle, (c * ((outside if c > 0 else inside) + grow), outer), (forward, front)))
            sides.append((s, c))
        return points, sides

    def cover(self, x, z):
        """The outer side of the first bone in side view: y there, share of the bone, forward and outward share."""
        (sx, sy, sz), axis, length = self.joints[0], self.axes[0], self.lengths[0]
        flat = hypot(axis[0], axis[2])
        forward = ((x - sx) * -axis[2] + (z - sz) * axis[0]) / flat
        level = share = ((x - sx) * axis[0] + (z - sz) * axis[2]) / (flat * flat * length)
        for _ in range(3):  # The cuts lean, so a wide place lies a little further up in side view.
            _, front, rear, _, outer = between(self.flesh[0], share)
            aside = forward / (front if forward > 0 else rear)
            out = (1 - min(1.0, abs(aside)) ** LEG_SQUARENESS) ** (1 / LEG_SQUARENESS)
            share = level + out * outer * axis[1] / (flat * length)
        y = sy + share * length * axis[1] + out * outer * flat - 0.4 * max(0.0, abs(aside) - 1)
        return y, share, max(-1.0, min(1.0, aside)), out


def swell(y, over, blend):
    """The larger of two half widths with a rounded step between them, and how much the second one counts."""
    t = clamp(0.5 + 0.5 * (over - y) / blend)
    return y + (over - y) * t + blend * t * (1 - t), t


def head_cut(cut):
    """Height and half width of the columns of a cut from the edge of the roof to the lip."""
    rim, lip_y, lip_z = cut[6], cut[13], cut[14]
    return [(rim, cut[2]), *((rim + (lip_z - rim) * f, y) for f, y in zip(SIDE, cut[7:13])), (lip_z, lip_y)]


def head_side(x, z):
    """Half width of the head at a place in side view, and its column."""
    rows = head_cut(between(SKULL_CUTS, x))
    for j, ((high, y0), (low, y1)) in enumerate(zip(rows, rows[1:])):
        if z >= low or j == len(rows) - 2:
            t = clamp((high - z) / (high - low))
            return y0 + (y1 - y0) * t + face_form(x, z), 4 + j + t


def face_form(x, z):
    return sum(rise * exp(-(((x - px) / rx) ** 2) - ((z - pz) / rz) ** 2) for px, pz, rx, rz, rise in FACE_FORMS)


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
            (0.11, 0.07),
        )
        self.arm = Limb(ARM, ARM_FLESH, (0.065, 0.03))

    def both(self, net, name, material):
        net.write(self.asset, "l_" + name, material, self.origins)
        net.mirrored().write(self.asset, "r_" + name, material, self.origins)

    def oval(self, body, name, material, pos, half, **attrs):
        for side, sign in (("l", 1), ("r", -1)):
            turn = {k: numbers((v[0], v[1] * sign, v[2]), 5) for k, v in attrs.items()}
            SubElement(
                self.bodies[body.replace("l_", side + "_")],
                "geom",
                name=f"{side}_{name}",
                type="ellipsoid",
                material=material,
                pos=numbers((pos[0], pos[1] * sign, pos[2]), 5),
                size=numbers(half, 5),
                **{"class": "hide"},
                **turn,
            )

    def leg_bones(self, way):
        """Shares of the bones of the left leg at a way down from the hip joint."""
        hip = smooth((way + 0.1) / 0.45)
        knee = smooth(0.5 + (way - self.leg.way(1, 0)) / 0.26)
        ankle = smooth(0.5 + (way - self.leg.way(2, 0)) / 0.14)
        toes = smooth(0.5 + (way - self.leg.way(2, 1)) / 0.1)
        return {
            "pelvis": 1 - hip,
            "l_thigh": hip * (1 - knee),
            "l_shin": knee * (1 - ankle),
            "l_metatarsus": ankle * (1 - toes),
            "l_foot": toes,
        }

    def leg_place(self, way, forward, out):
        """The bars of the flank run on across the leg, which is darkest in front and pale inside."""
        x = 0.395 * way + 0.24 * forward * (1 - 0.6 * smooth((way - 0.1) / 0.6)) + 0.9 * max(0.0, way - 0.1)
        fade = smooth((way - 1.0) / 0.35)
        column = 0.39 - 0.09 * forward + 0.17 * (1 - out)
        return place(x + (1.3 - x) * fade, column + (0.4 - 0.03 * forward - column) * fade)

    def arm_place(self, way, forward, out):
        way = max(-0.05, way)
        x = 1.31 - 0.87 * way + 0.05 * forward * (1 - 0.5 * smooth((way - 0.1) / 0.2))
        return place(x, 0.42 - 0.07 * forward + 0.15 * (1 - out))

    def flank(self, x, z, y=None):
        """How a limb changes the side of the trunk at a place in side view: half width, texture place, leg share."""
        station = between(STATIONS, x)
        _, back, belly, _, middle = station
        level = max(-1.0, min(1.0, (z - middle) / (back - middle if z > middle else middle - belly)))
        if y is None:
            y = half_width(station, level) if abs(level) < 1 else 0.0
        spot, leg = place(x, acos(bend(level, 4 / SQUARENESS)) / pi), 0.0
        for limb, near, fade, blend, color in (
            (self.leg, -0.7 < x < 0.7, (0.3, 0.32), 0.06, self.leg_place),
            (self.arm, 0.95 < x < 1.6, (0.35, 0.4), 0.035, self.arm_place),
        ):
            if not near or abs(level) >= 1:
                continue
            over, share, forward, out = limb.cover(x, z)
            stay = 1 - smooth((share - fade[0]) / fade[1])
            part = swell(y, over, blend)[1]
            y = swell(y, y - blend + (over - y + blend) * stay, blend)[0]
            way = limb.way(0, share)
            spot = mix(spot, color(way, forward, out), part)
            if limb is self.leg:
                leg = part * stay * smooth((way + 0.1) / 0.45)
        return y, spot, leg

    def trunk_row(self, net, x, levels):
        """One half cut of the body, with the swellings over thigh and upper arm."""
        _, back, belly, _, middle = between(STATIONS, x)
        base = smooth(0.5 + (x - self.origins["tail_base"][0]) / 0.7)
        tip = smooth(0.5 + (x - self.origins["tail_distal"][0]) / 0.6)
        points, places, bones = [], [], []
        for j, level in enumerate(levels):
            z = middle + level * (back - middle if level > 0 else middle - belly)
            y, spot, leg = self.flank(x, z)
            if 0 < j < len(levels) - 1:
                y += relief(x, z) * smooth(y / 0.08)
            else:
                y = 0.0
            points.append((x, y, z))
            places.append(spot if x < 1.55 else place(x, j / (len(levels) - 1)))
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
        cuts = [self.skull_cut(cut) for cut in SKULL_CUTS]
        heads = [
            net.row(
                [self.head_point(*p) for p in cut],
                [place(HEAD_PLACE + row[0] / 1000, j / COLUMNS) for j in range(COLUMNS + 1)],
                {"pelvis": 1.0},
            )
            for row, cut in zip(SKULL_CUTS, cuts)
        ]
        middle = STATIONS[-1][4]
        first = [net.points[i][2] for i in heads[0]]
        nape = [(z - middle) / (first[0] - middle if z > middle else middle - first[-1]) for z in first]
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
            rows.append(self.trunk_row(net, x, mix(trunk, nape, smooth((x - 1.55) / 0.6))))
        holes = {}
        for rings, (r0, r1), (c0, c1) in (
            (self.eye_rings, (6, 12), (5, 7)),
            (self.nostril_rings, (29, 31), (6, 8)),
            (self.ear_rings, (0, 2), (7, 9)),
        ):
            for r in range(r0, r1):
                holes.setdefault(len(rows) + r, set()).update(range(c0, c1))
            # Around the hole, from the middle of its front side upward.
            mid = (c0 + c1) // 2
            loop = [(r1, c) for c in range(mid, c0, -1)] + [(r, c0) for r in range(r1, r0, -1)]
            loop += [(r0, c) for c in range(c0, c1)] + [(r, c1) for r in range(r0, r1)]
            loop += [(r1, c) for c in range(c1, mid, -1)]
            nets = [[heads[r][c] for r, c in loop]]
            for points, inside in rings([cuts[r][c] for r, c in loop]):
                spots = [
                    place(HEAD_PLACE + 0.4, 12 / COLUMNS)  # the dark of the mouth line
                    if inside
                    else place(HEAD_PLACE + x / 1000, head_side(x, z)[1] / COLUMNS)
                    for x, _, z in points
                ]
                nets.append(net.row([self.head_point(*p) for p in points], spots, {"pelvis": 1.0}))
            net.loft(nets)
        rows += heads
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            net.strip(a, b, holes.get(i, ()))
        front = [self.head_point(x, 0, z) for x, z in SNOUT]
        net.strip(rows[-1], net.row(front, [place(2.9, j / COLUMNS) for j in range(COLUMNS + 1)], {"pelvis": 1.0}))
        net.mirrored(whole=True).write(self.asset, "axial_hide", "dermis", self.origins)

    def skull_cut(self, cut):
        """One half cut of the head: roof, side, lips with the mouth line between them, lower jaw and throat."""
        x, top, edge = cut[:3]
        lip_y, lip_z = cut[13:15]
        low_y, low_z, throat = cut[18:]
        gape = smooth((x - MOUTH_CORNER) / 18)  # how deep the mouth line is cut in
        shut = 1 - smooth((x - 205) / 50)  # behind its corner the lips run out into the cheek
        front = smooth((x - 590) / 60)  # the lower jaw ends behind the upper lip
        points = [(x, 0, top), *((x, f * edge, z) for f, z in zip(ROOF, cut[3:6]))]
        points += [(x, y, z) for z, y in head_cut(cut)[:-1]]
        jaw = [(x - 6 * front, y, lip_z + (low_z - lip_z) * f) for f, y in zip(JAW, cut[15:18])]
        lip = (x, lip_y, lip_z + 1.5 * gape)
        gap = (x - 9 * front, max(0.0, lip_y - 1.2 - 8 * gape), lip_z - 1.2 * (1 - gape))
        lower = (x - 6 * front, lip_y - 2 * gape, lip_z - 3)
        points += [lip, mix(gap, mix(lip, jaw[0], 0.33), shut), mix(lower, mix(lip, jaw[0], 0.67), shut), *jaw]
        points += [
            (x - 6 * front, low_y, low_z),
            (x - 6 * front, low_y * 0.55, 0.4 * low_z + 0.6 * throat),
            (x - 6 * front, 0, throat),
        ]
        return [(px, py + face_form(px, pz) * (4 < j < 18), pz) for j, (px, py, pz) in enumerate(points)]

    def eye_rings(self, loop):
        """Lids over the eyeball in a socket: furrow around the lids, their fold, their rim and its inner side."""
        middle, radius = EYEBALL
        ahead = unit((GAZE[1], -GAZE[0], 0))
        up = cross(ahead, GAZE)
        ahead, up = along((0, 0, 0), (0.988, ahead), (-0.156, up)), along((0, 0, 0), (0.988, up), (0.156, ahead))
        rings = [], [], [], []
        for i, corner in enumerate(loop):
            c, s = cos(TAU * i / len(loop)), sin(TAU * i / len(loop))
            a, b = 19 * c - 6.4, (13 if s > 0 else 15.5) * s * (1 - 0.15 * c * c) - 1.5
            rim = along(middle, (a, ahead), (b, up), (sqrt((radius + 2.8) ** 2 - a * a - b * b), GAZE))
            rings[0].append(along(mix(rim, corner, 0.7), (-3.5 if s > -0.4 else -2, GAZE)))
            rings[1].append(along(mix(rim, corner, 0.38), (2.6, GAZE)))
            rings[2].append(rim)
            rings[3].append(mix(middle, rim, 0.87))
        # The eyeball closes the opening; behind it the hide ends in a point.
        return [(ring, k == 3) for k, ring in enumerate(rings)] + [([along(middle, (-5, GAZE))], True)]

    def pit_rings(self, opening, count, cuts):
        """Rings around an oval opening in the side of the head: each cut grows the oval and lies above the skin."""
        (px, pz), (long, wide), slope = opening
        y = head_side(px, pz)[0]
        out = unit(
            (
                head_side(px - 8, pz)[0] - head_side(px + 8, pz)[0],
                16,
                head_side(px, pz - 8)[0] - head_side(px, pz + 8)[0],
            )
        )
        ahead = (cos(slope), 0, sin(slope))
        ahead = unit(along(ahead, (-sum(a * b for a, b in zip(ahead, out)), out)))
        up = cross(ahead, out)
        rings = []
        for grow, height, back in cuts:
            ring = []
            for i in range(count):
                t = TAU * i / count - slope
                c, s = cos(t), sin(t)
                lift = height + back * max(0.0, 0.7 * s - 0.7 * c)
                ring.append(along((px, y, pz), ((long + grow) * c, ahead), ((wide + grow) * s, up), (lift, out)))
            rings.append((ring, height < -2))
        return rings + [([along((px, y, pz), (cuts[-1][1] - 2, out))], True)]

    def nostril_rings(self, loop):
        return self.pit_rings(NOSTRIL, 12, ((4.5, 0.3, 1), (1, 1.5, 2), (-1.2, -1, 0), (-2.5, -8, 0)))

    def ear_rings(self, loop):
        return self.pit_rings(EAR, 8, ((5, 0.3, 0.5), (0.5, 1, 1), (-1.5, -7, 0)))

    def legs(self):
        net = Net()
        rows = []
        cuts = [(0, s, 22) for s in (-0.1, 0.02, 0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.81, 0.89, 0.96)]
        cuts += [(1, s, 22) for s in (0.03, 0.1, 0.17, 0.25, 0.34, 0.43)]
        cuts += [(1, s, 16) for s in (0.53, 0.63, 0.73, 0.82, 0.89, 0.95)]
        cuts += [(2, s, 16) for s in (0.01, 0.1, 0.21, 0.36, 0.52, 0.67, 0.79, 0.9)]
        for bone, share, count in cuts:
            way = self.leg.way(bone, share)
            points, sides = self.leg.ring(bone, share, count, -0.012 * (1 - smooth((way - 0.06) / 0.2)))
            spots = [self.leg_place(way, *side) for side in sides]
            for j, ((x, y, z), (_, out)) in enumerate(zip(points, sides)):
                points[j] = (x, y + relief(x, z) * smooth(2 * out), z)
                if way < 0.45 and out > 0:
                    spots[j] = mix(self.flank(x, z)[1], spots[j], smooth((way - 0.28) / 0.15))
            rows.append(net.row(points, spots, self.leg_bones(way)))
        top = self.leg.frame(0, -0.13)[0]
        rows.insert(0, net.row([top], [self.leg_place(0, 0, 1)], self.leg_bones(-0.1)))
        # Below the toe joints the leg ends in the pad of the heel; the toes begin in front of it.
        bx, by, bz = self.origins["l_foot"]
        px, py = HEEL_PAD[0][:2]
        for dx, dy, z, ahead, behind, inside, outside in (
            (0.0, 0.0, 0.068, 0.046, 0.071, 0.112, 0.114),
            (-0.004, 0.006, 0.046, 0.044, 0.078, 0.096, 0.118),
            (px, py - 0.012, 0.025, 0.05, 0.066, 0.068, 0.084),
            (px, py, 0.007, 0.04, 0.047, 0.05, 0.054),
        ):
            points = []
            for j in range(16):
                c, s = bend(cos(TAU * j / 16), 2.3), -bend(sin(TAU * j / 16), 2.3)
                points.append(
                    (bx + dx + s * (ahead if s > 0 else behind), by + dy + c * (outside if c > 0 else inside), z)
                )
            way = self.leg.way(2, 1) + bz - z
            rows.append(net.row(points, [self.leg_place(1.7, 0, 1)] * 16, self.leg_bones(way)))
        rows.append(net.row([(bx + px, by + py, 0.002)], [self.leg_place(1.7, 0, 0)], {"l_foot": 1.0}))
        net.loft(rows)
        self.both(net, "hindlimb_hide", "dermis")

    def tube(self, rows, side, bones, count, power=2.0):
        """A closed loft around a curved line: middle, half width along side, reach up and down; ends are points."""
        net = Net()
        rings = []
        for i, (middle, half, up, down) in enumerate(rows):
            if not half:
                rings.append(net.row([middle], None, bones))
                continue
            axis = unit(minus(rows[min(i + 1, len(rows) - 1)][0], rows[max(i - 1, 0)][0]))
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
        bones = {"l_foot": 1.0}

        def cut(start, way, d, half, top, bottom, waist):
            z = bottom + waist * (top - bottom)
            return (bx + start[0] + d * way[0], by + start[1] + d * way[1], z), half, top - z, z - bottom

        for toe, (start, end, _) in TOES.items():
            way = unit(minus(end, start))
            rows = [cut(start, way, *row, 0.42) for row in TOE_CUTS[toe]]
            rows.insert(0, (along(rows[0][0], (-0.012, (*way, 0))), 0, 0, 0))
            rows.append((along(rows[-1][0], (0.008, (*way, 0))), 0, 0, 0))
            self.both(self.tube(rows, (-way[1], way[0], 0.0), bones, 12, 2.2), f"digit_{toe}", "toe")
            tip, length, half = TOE_CLAWS[toe]
            way = unit(minus(tip, end))
            rows = [
                cut(tip, way, -share * length, half * wide, top, low, 0.35) for share, wide, top, low in TOE_CLAW_CUTS
            ]
            rows.insert(0, (along(rows[0][0], (-0.01, (*way, 0))), 0, 0, 0))
            rows.append(((bx + tip[0], by + tip[1], 0.007), 0, 0, 0))
            self.both(self.tube(rows, (-way[1], way[0], 0.0), bones, 10), f"ungual_{toe}", "claw")
        # The skin of the heel hides this cushion but for its lower side.
        (px, py, pz), (long, wide, deep) = HEEL_PAD
        self.oval("l_foot", "plantar_hide", "sole", (px, py, pz), (long - 0.014, wide - 0.014, deep))
        # The first toe hangs free on the inner rear side of the metatarsus.
        ankle = self.origins["l_metatarsus"]
        base, claw, tip = [along(ankle, (1, place)) for place in (*FIRST_TOE, FIRST_TOE_TIP)]
        bones = {"l_metatarsus": 1.0}
        way = unit(minus(claw, base))
        rows = [
            (along(base, (-0.045, way)), 0, 0, 0),
            (along(base, (-0.034, way)), 0.03, 0.03, 0.03),
            (base, 0.025, 0.026, 0.026),
            (mix(base, claw, 0.5), 0.0185, 0.0195, 0.021),
            (claw, 0.018, 0.02, 0.021),
            (along(claw, (0.012, way)), 0.0145, 0.0165, 0.0165),
            (along(claw, (0.016, way)), 0, 0, 0),
        ]
        side = unit(cross(way, (0.5, 0.6, 0.6)))
        self.both(self.tube(rows, side, bones, 10), "hallux_hide", "toe")
        way = unit(minus(tip, claw))
        end = along(tip, (0.009, way))
        rows = [
            (along(claw, (-0.004, way)), 0, 0, 0),
            (along(claw, (0.004, way)), 0.0115, 0.0145, 0.013),
            (mix(claw, end, 0.32), 0.011, 0.0145, 0.0115),
            (mix(claw, end, 0.58), 0.0085, 0.0118, 0.0075),
            (mix(claw, end, 0.83), 0.0046, 0.0064, 0.0035),
            (end, 0, 0, 0),
        ]
        self.both(self.tube(rows, side, bones, 8), "hallux_claw", "claw")

    def arms(self):
        net = Net()
        rows = []
        bones = {"pelvis": 1.0}
        cuts = [(0, s) for s in (-0.12, 0.05, 0.22, 0.39, 0.56, 0.72, 0.86, 0.97)]
        cuts += [(1, s) for s in (0.08, 0.19, 0.33, 0.5, 0.68, 0.86)] + [(2, s) for s in (0.02, 0.22, 0.45, 0.68, 0.88)]
        for bone, share in cuts:
            way = self.arm.way(bone, share)
            points, sides = self.arm.ring(bone, share, 14, -0.008 * (1 - smooth((way - 0.02) / 0.1)))
            spots = [self.arm_place(way, *side) for side in sides]
            for j, ((x, y, z), (_, out)) in enumerate(zip(points, sides)):
                if way < 0.2 and out > 0:
                    points[j] = (x, y + relief(x, z) * smooth(2 * out), z)
                    spots[j] = mix(self.flank(x, z)[1], spots[j], smooth((way - 0.1) / 0.09))
            rows.append(net.row(points, spots, bones))
        rows.insert(0, net.row([self.arm.frame(0, -0.2)[0]], [self.arm_place(0, 0, 1)], bones))
        rows.append(net.row([self.arm.frame(2, 0.95)[0]], [self.arm_place(0.6, 0, 1)], bones))
        net.loft(rows)
        self.both(net, "forelimb_hide", "dermis")
        for finger, (*joints, (tip, root, middle, wide)) in FINGERS.items():
            knuckle, claw = joints[0][0], joints[-1][0]
            chord = minus(tip, claw)
            length = size(chord)
            side = unit(cross(chord, minus(claw, joints[-2][0])))
            back = cross(side, unit(chord))  # the outer side of the curve
            horn = []
            for share, rise, deep, half in (
                (0.0, 0.0, root, 1.25),
                (0.1, 0.06, 0.97 * root, 1.3),
                (0.24, 0.125, 0.5 * (root + middle), 1.2),
                (0.4, 0.155, 1.12 * middle, 1.08),
                (0.57, 0.15, 0.88 * middle, 0.9),
                (0.75, 0.105, 0.58 * middle, 0.62),
                (0.9, 0.05, 0.28 * middle, 0.34),
            ):
                horn.append((along(claw, (share, chord), (rise * length, back)), half * wide, deep, deep))
            # The skin of the finger ends in a fold around the root of the horn.
            fold = [(horn[1][0], horn[1][1] + 0.004, horn[1][2] + 0.0035, horn[1][2] + 0.0035), (horn[2][0], 0, 0, 0)]
            rows = [(p, half, up, up) for p, half, up in joints]
            root_way = unit(minus(joints[1][0], knuckle))
            half, up = joints[0][1:]
            rows.insert(0, (along(knuckle, (-0.028, root_way)), 0.75 * half, 0.75 * up, 0.75 * up))
            rows.insert(0, (along(knuckle, (-0.036, root_way)), 0, 0, 0))
            self.both(self.tube(rows + fold, side, bones, 10), f"finger_{finger}", "toe")
            horn.insert(0, (along(claw, (-0.06, chord)), 0, 0, 0))
            horn.append((tip, 0, 0, 0))
            self.both(self.tube(horn, side, bones, 8), f"hand_claw_{finger}", "claw")

    def face(self):
        """Eyeballs, and the dark insides of nostrils and ears, behind the openings of the hide."""
        origin = self.origins["head"]

        def local(p):
            return minus(self.head_point(*p), origin)

        middle, radius = local(EYEBALL[0]), EYEBALL[1] / 1000
        gaze = unit(minus(local(GAZE), local((0, 0, 0))))
        self.oval("head", "eyelid", "orbit", middle, (radius,) * 3)
        for name, material, half, rise in (("eye", "iris", 0.016, 0.0005), ("pupil", "pupil", 0.006, 0.0009)):
            depth = sqrt(radius * radius - half * half)
            pos = along(middle, (depth, gaze))
            self.oval("head", name, material, pos, (half, half, radius + rise - depth), zaxis=gaze)
        for name, material, ((x, z), (long, wide), slope) in (("naris", "nostril", NOSTRIL), ("ear", "fold", EAR)):
            pos = local((x, head_side(x, z)[0] - 9, z))
            self.oval("head", name, material, pos, (0.0008 * long, 0.003, 0.0008 * wide), euler=(0, -slope, 0))

    def build(self):
        self.body_hide()
        self.legs()
        self.toes()
        self.arms()
        self.face()


def add_surface(asset, bodies, directory: Path):
    Surface(asset, bodies, directory).build()
