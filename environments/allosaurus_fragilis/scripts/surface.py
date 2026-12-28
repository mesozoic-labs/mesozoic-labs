"""Generate textured surface meshes in meters around a separately defined rigid plant.

Every part is a closed net of triangles through a row of cuts.  The cuts of the trunk and the legs stand in
proportions.py, the others here; tests/test_skin.py names the sources of these and says how sure they are.  One hide
runs from the tail tip to the snout.  Legs and arms are nets of their own that begin inside the trunk.  The hide of the
trunk swells over the root of each limb, so that limb and flank share one surface there, and both follow the same share
of the moving bone.  Only the left half is written down; the right half is its mirror image.  Pigmentation is an
artistic choice.
"""

import struct
import zlib
from bisect import bisect_right
from math import acos, atan2, cos, exp, floor, hypot, pi, radians, sin, sqrt
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree.ElementTree import SubElement

if TYPE_CHECKING or __package__:
    from .proportions import (
        FIRST_TOE_TIP,
        HEEL_PAD,
        LEG_FLESH,
        LEG_SQUARENESS,
        METATARSUS,
        SOLE,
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
        METATARSUS,
        SOLE,
        SQUARENESS,
        STATIONS,
        TAIL_TIP,
        TOES,
        half_width,
    )

TAU = 2 * pi

# Cuts of the head in millimeters: x along the upper tooth row from the jaw joint, z up from it.  Each row is one cut:
# x, middle of the roof, half width at the edge of the roof, roof at 0.54, 0.78 and 0.91 of that width and at the edge,
# half widths at six heights between edge and lip, lip or cheek edge (y, z), half widths of the lower jaw at 0.3, 0.62
# and 0.92 of its depth, its lower edge (y, z), middle of the throat.
SKULL_CUTS = (
    (-30, 357, 104, 341, 324, 308, 290, 110, 125, 128, 131, 137, 140, 136, -8, 130, 112, 82, 52, -71, -72),
    (-10, 354, 106, 340, 324, 308, 293, 113, 130, 128, 127, 141, 148, 145, -8, 139, 124, 96, 60, -71, -71),
    (10, 351, 108, 338, 323, 308, 295, 116, 134, 134, 133, 145, 154, 152, -8, 147, 134, 108, 66, -72, -71),
    (40, 345, 113, 341, 327, 314, 301, 121, 137, 138, 140, 147, 155, 155, -3, 152, 139, 115, 66, -75, -73),
    (65, 340, 115, 340, 326, 313, 303, 125, 139, 138, 140, 147, 154, 153, 0, 151, 137, 113, 65, -82, -79),
    (90, 318, 118, 321, 318, 314, 307, 128, 139, 137, 139, 144, 152, 150, 2, 148, 135, 111, 64, -92, -88),
    (115, 306, 117, 312, 315, 312, 309, 124, 134, 132, 134, 141, 148, 146, 5, 144, 132, 108, 62, -102, -97),
    (140, 301, 108, 305, 307, 307, 306, 111, 116, 116, 124, 136, 143, 141, 10, 139, 127, 104, 60, -105, -100),
    (158, 299, 92, 299, 300, 301, 301, 95, 102, 99, 107, 125, 138, 136, 15, 134, 123, 100, 58, -106, -101),
    (169, 298, 89, 299, 302, 307, 309, 93, 99, 96, 100, 117, 135, 133, 18, 131, 120, 97, 57, -107, -102),
    (177, 297, 90, 299, 307, 322, 327, 97, 97, 95, 94, 111, 132, 130, 20, 128, 118, 95, 56, -108, -103),
    (188, 297, 93, 300, 314, 335, 339, 100, 96, 94, 92, 108, 129, 126, 25, 125, 115, 93, 55, -107, -102),
    (200, 296, 96, 301, 317, 338, 341, 102, 95, 94, 91, 106, 125, 122, 31, 121, 112, 90, 54, -106, -101),
    (214, 296, 96, 301, 317, 335, 338, 102, 94, 93, 93, 105, 120, 117, 38, 115, 107, 87, 52, -105, -101),
    (228, 295, 94, 300, 314, 328, 331, 99, 93, 93, 95, 103, 114, 111, 44, 109, 102, 83, 52, -103, -100),
    (243, 294, 93, 299, 311, 322, 325, 97, 90, 90, 94, 101, 108, 106, 52, 103, 96, 80, 52, -102, -101),
    (260, 294, 90, 298, 307, 316, 318, 93, 87, 86, 90, 97, 103, 100, 61, 97, 91, 76, 52, -101, -100),
    (278, 293, 86, 296, 302, 310, 314, 87, 81, 78, 82, 91, 98, 95, 72, 94, 88, 72, 55, -96, -97),
    (297, 292, 81, 294, 299, 306, 309, 82, 74, 73, 77, 85, 94, 92, 75, 90, 85, 69, 56, -89, -91),
    (318, 290, 74, 292, 296, 300, 303, 75, 69, 71, 74, 81, 91, 90, 74, 87, 82, 66, 53, -81, -83),
    (340, 289, 71, 290, 293, 295, 297, 71, 65, 66, 71, 80, 90, 89, 68, 86, 80, 64, 51, -72, -74),
    (370, 287, 68, 288, 290, 292, 294, 68, 62, 64, 69, 78, 88, 87, 61, 85, 79, 61, 49, -58, -59),
    (400, 285, 60, 286, 289, 290, 291, 61, 57, 61, 66, 75, 87, 86, 53, 84, 78, 59, 47, -46, -47),
    (430, 283, 50, 285, 288, 290, 291, 51, 52, 58, 63, 75, 86, 85, 46, 83, 77, 56, 44, -39, -40),
    (460, 279, 37, 281, 283, 284, 285, 39, 49, 60, 70, 78, 84, 83, 44, 81, 74, 52, 41, -35, -36),
    (490, 271, 31, 273, 275, 277, 278, 33, 41, 49, 65, 71, 81, 80, 45, 79, 72, 48, 37, -31, -32),
    (515, 263, 28, 265, 266, 267, 267, 29, 34, 42, 60, 70, 77, 76, 48, 75, 67, 46, 34, -27, -29),
    (540, 254, 27, 255, 255, 256, 257, 28, 29, 38, 51, 66, 72, 71, 53, 70, 64, 42, 30, -23, -24),
    (565, 245, 22, 243, 242, 241, 241, 23, 26, 34, 51, 62, 65, 64, 58, 64, 57, 37, 24, -19, -20),
    (585, 235, 18, 233, 232, 231, 231, 19, 21, 30, 49, 56, 61, 60, 59, 59, 51, 33, 18, -15, -16),
    (605, 223, 14, 221, 220, 219, 218, 15, 18, 29, 44, 52, 56, 55, 59, 54, 47, 30, 14, -7, -8),
    (625, 201, 12, 198, 196, 196, 195, 14, 20, 32, 40, 45, 47, 46, 58, 46, 43, 26, 11, 14, 13),
    (640, 169, 15, 165, 163, 162, 161, 16, 23, 28, 33, 35, 35, 34, 58, 38, 38, 35, 22, 26, 24),
    (650, 129, 9, 126, 124, 124, 123, 11, 15, 17, 17, 17, 17, 16, 59, 25, 24, 21, 13, 28.5, 28),
)
ROOF = (0.54, 0.78, 0.91)
SIDE = (0.035, 0.2, 0.36, 0.53, 0.7, 0.86)
JAW = (0.3, 0.62, 0.92)
# The snout closes on the middle plane: x and z of every column.
SNOUT = (
    (653, 118), (654, 114), (655, 111), (656, 108), (656, 105), (657, 102), (657, 97), (658, 89), (658, 81), (658, 73),
    (657, 66), (655, 60), (646, 59), (650, 56), (650, 48), (649, 40), (647, 34), (645.5, 30), (644.5, 28.5), (644, 28),
)  # fmt: skip
# Soft forms of the face that the cuts are too coarse for: place (x, z), reach along both, rise in millimeters.
FACE_FORMS = (
    (340, 210, 92, 66, -6.5),  # thin skin over the air space before the eye
    (165, 286, 42, 12, 5.0),  # brow
    (225, 118, 75, 28, 3.5),  # cheek bone
    (95, 215, 50, 55, 4.0),  # jaw muscle behind the eye
    (80, -40, 75, 42, 4.0),  # jaw muscle at the rear of the lower jaw
    (552, 185, 36, 26, -2.5),  # behind the nostril
    (430, 6, 130, 17, -3.0),  # between lower lip and lower edge of the jaw
    (165, 30, 85, 13, -3.0),  # behind the corner of the mouth, between cheek and lower jaw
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
# The dark openings of eye, nostril and ear in the picture: place, half axes, slope of the long one.
OPENINGS = (((164, 250), (19, 14.5), 0.0), NOSTRIL, EAR)

# Muscles that show through the skin, in millimeters: soft edge, then along the line x, z, half width and rise.
MUSCLES = (
    (
        60,
        ((235, 1800, 60, 2), (270, 1620, 70, 6), (295, 1420, 70, 7.5), (315, 1250, 55, 6), (330, 1130, 40, 2)),
    ),  # thigh
    (60, ((60, 1830, 105, 2), (100, 1600, 105, 4), (160, 1380, 90, 6), (220, 1200, 65, 4), (260, 1080, 42, 1))),
    (60, ((-230, 1660, 70, 2), (-150, 1470, 75, 5), (-40, 1320, 68, 6.5), (80, 1190, 52, 5), (160, 1090, 38, 2))),
    (90, ((-1750, 1620, 42, 1), (-1350, 1620, 72, 4), (-950, 1600, 98, 5), (-620, 1560, 112, 6), (-340, 1490, 100, 6))),
    (60, ((188, 1102, 52, 3), (100, 1021, 60, 6), (53, 929, 56, 7), (34, 832, 44, 4.5), (30, 745, 28, 1))),  # calf
    (60, ((314, 986, 40, 2), (246, 872, 44, 4.5), (170, 745, 37, 4), (96, 616, 27, 3), (40, 496, 18, 1.5))),  # shin
    (70, ((1400, 1470, 46, 3), (1310, 1385, 66, 8), (1190, 1315, 62, 7), (1050, 1265, 38, 2))),  # breast
    (55, ((1330, 1600, 42, 4), (1275, 1510, 58, 7), (1210, 1410, 54, 7), (1165, 1360, 34, 2))),  # shoulder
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
# Where the thigh leaves the trunk, in meters down it: it comes up from under the hide, the hide begins to fall back to
# the side of the trunk, and it has arrived there.
LEAVE = (0.16, 0.2, 0.6)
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
        (0.75, 0.06, 0.06, 0.046, 0.051),
        (1.0, 0.06, 0.064, 0.05, 0.054),
    ),
    (
        (0.0, 0.06, 0.064, 0.05, 0.054),
        (0.25, 0.062, 0.062, 0.047, 0.05),
        (0.5, 0.056, 0.058, 0.042, 0.045),
        (0.75, 0.05, 0.05, 0.039, 0.042),
        (1.0, 0.048, 0.048, 0.037, 0.039),
    ),
    (
        (0.0, 0.048, 0.048, 0.037, 0.039),
        (0.33, 0.058, 0.05, 0.0275, 0.0285),
        (0.6, 0.036, 0.05, 0.028, 0.029),
        (0.88, 0.031, 0.0475, 0.0235, 0.024),
    ),
)
# Three cuts across the upper arm.  Trunk and arm have the same points on them: at the first the arm still lies under
# the hide, at the second both meet, and at the third the hide lies under the arm.
ARM_SEAM = (1.26, 1.22, 1.18)
# Fingers: joints and middles of the bones with half width across the finger and half height in the plane of its bend;
# then the claw: tip of the horn, half its depth at the root and in the middle, half its width.
FINGERS = {
    1: (
        ((1.238, 0.235, 1.016), 0.028, 0.032),
        ((1.272, 0.221, 0.967), 0.0215, 0.026),
        ((1.305, 0.206, 0.919), 0.0225, 0.0255),
        ((1.353, 0.082, 0.851), 0.0355, 0.018, 0.0085),
    ),
    2: (
        ((1.219, 0.235, 0.948), 0.028, 0.03),
        ((1.231, 0.225, 0.903), 0.0195, 0.0225),
        ((1.243, 0.215, 0.858), 0.022, 0.025),
        ((1.253, 0.195, 0.82), 0.0185, 0.021),
        ((1.263, 0.174, 0.783), 0.02, 0.023),
        ((1.274, 0.066, 0.74), 0.029, 0.0145, 0.007),
    ),
    3: (
        ((1.186, 0.235, 0.957), 0.019, 0.022),
        ((1.189, 0.225, 0.912), 0.014, 0.016),
        ((1.19, 0.211, 0.879), 0.012, 0.014),
        ((1.192, 0.183, 0.843), 0.0115, 0.0135),
        ((1.193, 0.105, 0.818), 0.018, 0.0095, 0.005),
    ),
}
# Toes along the line of TOES: half width of a cut, then a point of its back and one of its sole, each by the way from
# the start of that line and the height above the ground.  The first four cuts lie in the metatarsus and only lift the
# skin of the instep; the next ones belong to the net of the foot, down to the first crease.  From there on each toe is
# a skin of its own.  Pads lie under the joints, creases between them.
INSTEP, CREASE = 4, {2: 6, 3: 6, 4: 5}
TOE_CUTS = {
    2: (
        (0.022, -0.108, 0.175, -0.14, 0.12),
        (0.036, -0.089, 0.149, -0.14, 0.075),
        (0.044, -0.064, 0.122, -0.105, 0.036),
        (0.041, -0.038, 0.0995, -0.066, 0.016),
        (0.0345, -0.016, 0.0845, -0.03, 0.006),
        (0.0305, 0.003, 0.076, 0.0, 0.001),
        (0.0265, 0.04, 0.07, 0.04, 0.009),
        (0.0325, 0.08, 0.0665, 0.08, 0.001),
        (0.029, 0.113, 0.047, 0.113, 0.001),
        (0.019, 0.136, 0.03, 0.136, 0.005),
    ),
    3: (
        (0.028, -0.096, 0.18, -0.15, 0.12),
        (0.042, -0.08, 0.147, -0.14, 0.07),
        (0.047, -0.059, 0.12, -0.105, 0.034),
        (0.042, -0.033, 0.1005, -0.062, 0.014),
        (0.0365, -0.012, 0.0875, -0.026, 0.005),
        (0.0335, 0.006, 0.0805, 0.003, 0.001),
        (0.029, 0.042, 0.0745, 0.042, 0.009),
        (0.0365, 0.085, 0.073, 0.085, 0.001),
        (0.0305, 0.122, 0.066, 0.122, 0.009),
        (0.038, 0.16, 0.062, 0.16, 0.001),
        (0.034, 0.198, 0.044, 0.198, 0.001),
        (0.021, 0.224, 0.029, 0.224, 0.005),
    ),
    4: (
        (0.022, -0.073, 0.17, -0.105, 0.115),
        (0.035, -0.057, 0.143, -0.1, 0.07),
        (0.0415, -0.036, 0.114, -0.07, 0.034),
        (0.0385, -0.014, 0.0945, -0.036, 0.012),
        (0.034, 0.007, 0.082, -0.006, 0.002),
        (0.0305, 0.03, 0.0765, 0.026, 0.007),
        (0.0335, 0.056, 0.0715, 0.056, 0.001),
        (0.0295, 0.087, 0.0655, 0.087, 0.009),
        (0.0325, 0.12, 0.0605, 0.12, 0.001),
        (0.0285, 0.14, 0.055, 0.143, 0.001),
        (0.019, 0.158, 0.034, 0.161, 0.005),
    ),
}
# The foot in millimeters from the base of the middle toe, along the 20 lines that run down the leg, from the front over
# the outer side, the rear and the inner side.  Each line: x and y at 107 mm above the ground, for the lines beside the
# toes also at 78 and 45 mm, then x, y and height at the rim of the sole.  The heel is the pad under the base of the
# outer toe; the bases of the other toes stay clear of the ground.  The toes grow out of the gaps between lines 14 and
# 18, 18 and 2, 2 and 6.
FOOT = (
    (77, -2, 62, -2, 12),
    (69, 20, 60, 22, 13),
    (45, 46, 48, 47, 48, 47, 45, 48, 18),
    (40, 66, 37, 66, 11),
    (40, 88, 32, 88, 9),
    (25, 104, 20, 107, 11),
    (5, 119, 4, 124, 1, 127, -5, 125, 16),
    (-35, 105, -41, 112, -48, 117, -49, 113, 14),
    (-58, 75, -68, 84, -76, 88, -71, 84, 18),
    (-70, 38, -78, 45, -84, 52, -76, 54, 19),
    (-73, 0, -77, 5, -79, 14, -69, 24, 19),
    (-70, -35, -70, -36, -64, -28, -52, -8, 22),
    (-57, -80, -57, -85, -49, -78, -34, -56, 21),
    (-22, -112, -20, -118, -13, -113, 0, -94, 20),
    (28, -120, 29, -128, 32, -129, 37, -122, 20),
    (52, -108, 48, -110, 15),
    (65, -90, 55, -91, 13),
    (62, -69, 57, -68, 13),
    (51, -44, 55, -44, 57, -44, 55, -45, 19),
    (69, -22, 61, -24, 13),
)
# Horn of the toes: tip from the base of the middle toe, length from the claw joint, half width at the root.
TOE_CLAWS = {2: ((0.299, -0.153), 0.126, 0.018), 3: ((0.386, 0.030), 0.123, 0.018), 4: ((0.266, 0.174), 0.094, 0.0155)}
# Its shape: share of the way back from the tip, width, height of the back and of the lower side.
TOE_CLAW_CUTS = (
    (1.0, 0.92, 0.054, 0.016),
    (0.82, 1.0, 0.0545, 0.011),
    (0.64, 0.92, 0.0505, 0.0075),
    (0.44, 0.78, 0.042, 0.005),
    (0.25, 0.58, 0.031, 0.0035),
    (0.08, 0.36, 0.018, 0.0025),
)
# The first toe from the ankle: a ridge on the metatarsus that runs down to it (middle, radius), its joint with the
# metatarsus and the joint of its claw.
FIRST_TOE_ROOT = (
    ((0.03, -0.034, -0.104), 0.008),
    ((0.0325, -0.05, -0.165), 0.0165),
    ((0.033, -0.082, -0.222), 0.0235),
)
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


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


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
# The picture shows the left half of the body from the tail tip to the snout, back up, and below it the skin of leg and
# arm, each cut open along front and rear, so that its outer and its inner side share one strip.
WIDTH, HIDE_ROWS, LIMB_ROWS = 2048, 256, 96
# Places along the body in meters from the hip joints, and where they lie across the picture: the head gets a quarter.
CHART = ((-4.95, 0.002), (-0.6, 0.39), (2.15, 0.76), (2.97, 0.998))
HEAD_PLACE = 2.23  # where the jaw joint lies on that line
# The strips of the limbs: first and last column, and the meters down the limb that lie there.
LEG_STRIP, ARM_STRIP = (4, 1294, -0.12, 2.28), (1310, 2040, -0.1, 0.9)


def chart(value, known):
    """Read CHART from place to picture (known 0) or from picture to place (known 1)."""
    i = max(0, min(len(CHART) - 2, bisect_right(CHART, value, key=lambda row: row[known]) - 1))
    a, b = CHART[i], CHART[i + 1]
    return a[1 - known] + (value - a[known]) * (b[1 - known] - a[1 - known]) / (b[known] - a[known])


def place(x, column):
    """Texture coordinates of a place along the body; the column counts from the back (0) to the belly (1)."""
    return round(chart(x, 0), 3 if x < 2.14 else 4), round((5 + 246 * column) / (HIDE_ROWS + LIMB_ROWS), 3)


def snout(x):
    """Millimeters along the head as the skin runs: the front of the snout turns down, so it needs more room."""
    return x + 0.012 * max(0, x - 585) ** 2


def unroll(s):
    """The reverse of snout()."""
    return s if s < 585 else 585 + (sqrt(1 + 0.048 * (s - 585)) - 1) / 0.024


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
    horn = smooth((x - 150) / 25) * smooth((345 - x) / 90) * smooth((column - 1.6) / 1.2) * smooth((6 - column) / 1.2)
    stripe = smooth((x + 110) / 60) * smooth((150 - x) / 25)
    stripe *= smooth(1.4 - abs(column - 6.6 + 0.004 * (150 - x)) / 0.75)
    tear = smooth((x - 170) / 20) * smooth((330 - x) / 110) * smooth(1.35 - abs(column - 6.7 - 0.011 * (x - 170)) / 0.7)
    saddle = smooth((x - 415) / 45) * smooth((575 - x) / 60) * smooth((6.4 - column + 2 * blotch) / 2.4)
    lips = smooth((x - MOUTH_CORNER) / 30) * smooth(1.5 - abs(column - 11.2) / 0.7) * cloud(x / 11, 7)
    line = smooth((x - MOUTH_CORNER) / 10) * smooth(3.6 - 6 * abs(column - 12))
    dark = max(0.62 * horn, 0.5 * stripe, 0.42 * tear, 0.46 * saddle * (0.5 + blotch), 0.3 * lips, line)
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


def limb_pigment(way, around, scale):
    """A limb: olive in front, paler behind, with dark bands that fade toward foot or hand."""
    way /= scale
    blotch = cloud(way * 22, around * 5)
    olive = 0.74 - 0.46 * smooth((around - 0.2) / 0.8) + 0.12 * (blotch - 0.5)
    at = way + 0.06 * around + 0.05 * (cloud(way * 5, around * 3 + 40) - 0.5)
    dark = 0.0
    for middle, half, depth in ((0.4, 0.04, 0.6), (0.63, 0.042, 0.62), (0.88, 0.036, 0.5), (1.12, 0.03, 0.32)):
        dark = max(dark, depth * smooth(1.5 - abs(at - middle) / half))
    # Where the limb still lies against the body, the bands end before they reach its edges.
    dark *= max(smooth((way - 0.5) / 0.2), smooth((around - 0.06) / 0.3) * smooth((0.75 - around) / 0.25))
    return olive, max(dark * (1 - 0.7 * smooth((around - 0.45) / 0.45)), 0.14 * smooth((way - 1.5) / 0.3))


def coat(x, z, column, limbs):
    """The trunk, whose pigment turns into that of a limb over its root."""
    olive, dark = body_pigment(x, column)
    for limb in limbs:
        way, aside = limb.beside(x, z)
        k = limb.scale
        part = (
            smooth((way / k + 0.04) / 0.3)
            * (1 - smooth((abs(aside) - 0.72) / 0.45))
            * (1 - smooth(way / k / 0.15 - 3.4))
        )
        if part:
            tone, bands = limb_pigment(way, limb.around(aside), k)
            olive += (tone - olive) * part
            # The bands of the leg begin on the leg itself, so that none stays behind when it swings.  The arm is still.
            dark += ((bands if k < 1 else 0) - dark) * part
    return olive, dark


def opening_pigment():
    """The dark rims and insides of eye, nostril and ear: how dark the pixels of the picture near them are."""
    dark = {}
    for (px, pz), (long, wide), slope in OPENINGS:
        c, s, reach = cos(slope), sin(slope), 1.6 * max(long, wide)
        first, last = (int(WIDTH * chart(HEAD_PLACE + snout(px + side * reach) / 1000, 0)) for side in (-1, 1))
        for col in range(first, last + 1):
            x = unroll(1000 * (chart((col + 0.5) / WIDTH, 1) - HEAD_PLACE))
            heights = [z for z, _ in head_cut(between(SKULL_CUTS, x))]
            for row in range(int(4.5 + 246 * 4 / COLUMNS) + 1, int(4.5 + 246 * 11 / COLUMNS)):
                column = (row - 4.5) / 246 * COLUMNS - 4
                j = int(column)
                dx, dz = x - px, heights[j] + (heights[j + 1] - heights[j]) * (column - j) - pz
                far = hypot((dx * c + dz * s) / long, (dz * c - dx * s) / wide)
                dark[row, col] = 0.95 * smooth((1.5 - far) / 0.35)
    return dark


def write_hide(file, limbs):
    """Paint the hide with fine grain, in 16 steps from sand to olive times 16 steps toward dark."""
    openings = opening_pigment()
    height, across, down = HIDE_ROWS + LIMB_ROWS, 4, 2
    # The pigment on every fourth column and every second row, and for all columns the grains along and around.
    sheet, grains = [[] for _ in range(height // down + 1)], []
    for col in range(WIDTH + across):
        x = chart((col + 0.5) / WIDTH, 1)
        cut = between(STATIONS, x)
        _, back, belly, half, middle = cut
        limb = limbs[col > 1301]
        first, last, start, end = limb.strip
        way = start + (col + 0.5 - first) / (last - first) * (end - start)
        # Grains of 7 mm on the body, 4 mm on the head and 5 mm on the limbs.
        grain = (0.004, 162) if x > 2.15 else (0.007, 1.3 * (back - belly + half) / 0.007)
        girth, flat = limb.girth(way)
        lines = limbs[1].lines(x)
        steps = [grain[1] * (b - a) for a, b in zip(lines, lines[1:])]
        if lines[-4] > 0.9:  # The last three lines cross the breast, 5 cm apart.
            steps[-3:] = [7.5] * 3
        grains.append(
            (
                floor(x / grain[0]),
                [sum(steps[:j]) for j in range(COLUMNS)],
                steps,
                floor(way / 0.005),
                girth / 0.005,
                flat,
            )
        )
        if col % across:
            continue
        near = [limb for limb in limbs if abs(x - limb.joints[0][0]) < 0.9 * limb.scale + 0.1]
        head = smooth((x - 2.14) / 0.12)
        for row, line in enumerate(sheet):
            if row * down < HIDE_ROWS:
                line_no = COLUMNS * clamp((row * down - 4.5) / 246)
                j = min(int(line_no), COLUMNS - 1)
                column = lines[j] + (lines[j + 1] - lines[j]) * (line_no - j)
                level = bend(cos(pi * column), SQUARENESS)
                z = middle + level * (back - middle if level > 0 else middle - belly)
                color = coat(x, z, column, near) if head < 1 else (0, 0)
                if head:
                    color = mix(color, face_pigment(unroll(1000 * (x - HEAD_PLACE)), line_no), head)
                root = 0, 0, 0
            else:
                around = clamp((row * down - HIDE_ROWS - 2.5) / 90)
                color = limb_pigment(way, around, limb.scale)
                # The pigment of the trunk runs out onto the limb, farthest along its front and rear edge.
                merge = 1 - smooth((way / limb.scale - 0.12 - 0.38 * smooth(abs(2 * around - 1) / 0.5 - 1)) / 0.2)
                x_side = column = 0
                if merge:
                    x_side, z = limb.side(way, around)
                    column = acos(bend(cut_level(between(STATIONS, x_side), z), 4 / SQUARENESS)) / pi
                    color = mix(color, coat(x_side, z, column, limbs), merge)
                root = merge, x_side, column
            line.append((clamp(color[0]), clamp(color[1]), *root))
    noise = [chance(i, 0) for i in range(8192)]
    pixels = bytearray()
    for row in range(height):
        pixels.append(0)  # PNG filter None
        above, below = sheet[row // down], sheet[row // down + 1 if row % down else row // down]
        line = [mix(a, b, 0.5) for a, b in zip(above, below)]
        limb = row >= HIDE_ROWS
        around = (row - HIDE_ROWS - 2.5) / 90 if limb else (row - 4.5) / 246
        lean = sin(TAU * around) / TAU
        j = max(0, min(COLUMNS - 1, floor(around * COLUMNS)))
        beyond = around * COLUMNS - j
        for col in range(WIDTH):
            near, far, t = line[col // across], line[col // across + 1], col % across / across
            olive, dark = near[0] + (far[0] - near[0]) * t, near[1] + (far[1] - near[1]) * t
            if (row, col) in openings:
                dark = max(dark, openings[row, col])
            place, starts, steps, fine, turns, flat = grains[col]
            if limb:
                speck = noise[(fine + 977 * int((around + flat * lean) * turns + 9)) & 8191]
                if near[2] and far[2]:  # On the root of a limb lies the grain of the trunk beside it.
                    part, x, column = (p + (q - p) * t for p, q in zip(near[2:], far[2:]))
                    _, back, belly, half, _ = between(STATIONS, x)
                    cell = floor(x / 0.007) + 977 * int(column * 1.3 * (back - belly + half) / 0.007 + 9)
                    speck += (noise[cell & 8191] - speck) * part
            else:
                speck = noise[(place + 977 * int(starts[j] + beyond * steps[j] + 9)) & 8191]
            speck -= 0.5
            olive = 15 * olive + (0.4 + 1.5 * olive) * speck + noise[(col * 353 + row * 1613) & 8191]
            dark = 15 * dark + 1.5 * speck + 0.5
            pixels.append(16 * max(0, min(15, int(olive))) + max(0, min(15, int(dark))))
    palette = bytes(
        round(c) for step in range(16) for dark in range(16) for c in mix(mix(SAND, OLIVE, step / 15), DARK, dark / 15)
    )

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", WIDTH, height, 8, 3, 0, 0, 0)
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
    """Points with their place in the picture of the hide and their share of each bone, and triangles between them."""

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
        faces = self.faces
        if whole:
            net.points, net.places, net.bones = list(self.points), list(self.places), list(self.bones)
            # A triangle that lies in the middle plane would meet itself.
            faces = [face for face in faces if any(abs(self.points[i][1]) > 1e-9 for i in face)]
            net.faces = list(faces)
        twin = {}
        for i, (x, y, z) in enumerate(self.points):
            if whole and abs(y) < 1e-9:
                twin[i] = i
                continue
            bones = {("r" + name[1:] if name.startswith("l_") else name): part for name, part in self.bones[i].items()}
            twin[i] = net.row([(x, -y, z)], [self.places[i]], bones)[0]
        net.faces += [(twin[a], twin[c], twin[b]) for a, b, c in faces]
        return net

    def write(self, asset, name, material, origins, digits=3):
        used = {}
        for face in self.faces:
            for i in face:
                used.setdefault(i, len(used))
        skin = SubElement(asset, "skin", name=name, material=material, group="2")
        skin.set("vertex", numbers(v for i in used for v in self.points[i]))
        skin.set("face", " ".join(str(used[i]) for face in self.faces for i in face))
        if material == "dermis":
            skin.set("texcoord", numbers((v for i in used for v in self.places[i]), digits))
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

    def __init__(self, joints, flesh, turns, strip, scale):
        self.joints, self.flesh, self.turns, self.strip = joints, flesh, turns, strip
        self.scale = scale  # of everything that happens over the length of the root: 1 for the leg
        self.lengths = [size(minus(b, a)) for a, b in zip(joints, joints[1:])]
        self.axes = [unit(minus(b, a)) for a, b in zip(joints, joints[1:])]

    def way(self, bone, share):
        """Meters down the limb from its first joint."""
        return sum(self.lengths[:bone]) + share * self.lengths[bone]

    def place(self, way, around):
        """Texture coordinates of the skin of the limb, from its front (0) to its rear (1)."""
        first, last, start, end = self.strip
        column = first + (last - first) * (way - start) / (end - start)
        return column / WIDTH, (HIDE_ROWS + 3 + 90 * around) / (HIDE_ROWS + LIMB_ROWS)

    def frame(self, bone, share):
        """Middle, front and outer direction of a cut, and its reach to front, rear, inner and outer side.

        The cuts turn evenly over a stretch around each joint.  The tables give the flesh square to the bone, so a cut
        that leans is longer in the plane of the bend and has the reach of the places where its ends lie.  Beyond the
        joint it ends on a ball that fills the bend.
        """
        axis, way = self.axes[bone], share * self.lengths[bone]
        near = []
        if bone + 1 < len(self.axes):
            near.append((bone + 1, 1, self.lengths[bone] - way, self.turns[bone]))
        if bone:
            near.append((bone - 1, -1, way, self.turns[bone - 1]))
        for other, _, away, turn in near:
            axis = mix(axis, self.axes[other], max(0.0, 0.5 - away / (2 * turn)))
        axis = unit(axis)
        front = unit((-axis[2], 0, axis[0]))
        reach = between(self.flesh[bone], share)[1:]
        lean = dot(axis, self.axes[bone])
        for k, sign in ((0, 1), (1, -1)):
            for _ in range(3 if lean < 0.9999 else 0):
                there = share + sign * reach[k] * dot(front, self.axes[bone]) / self.lengths[bone]
                reach[k] = between(self.flesh[bone], there)[1 + k] / lean
            for _, end, away, _ in near:
                if sign * end * reach[k] * dot(front, self.axes[bone]) > away:
                    ball = (1.0, 1.1)[k] * self.flesh[bone][-1 if end > 0 else 0][1 + k]
                    behind = -sign * end * away * dot(front, self.axes[bone])
                    reach[k] = sqrt(behind * behind - away * away + ball * ball) - behind
        return mix(self.joints[bone], self.joints[bone + 1], share), front, cross(front, axis), reach

    def ring(self, bone, share, count):
        """Points of a cut from the front over the outer side, each with its way around and its outward share."""
        middle, front, outer, (ahead, behind, inside, outside) = self.frame(bone, share)
        fill = sqrt(TAU / count / sin(TAU / count))  # A cut with few corners holds less than the round form.
        points, sides = [], []
        for j in range(count):
            out, forward = sin(TAU * j / count), cos(TAU * j / count)
            sides.append((acos(forward) / pi, out))
            c, s = bend(out, LEG_SQUARENESS), bend(forward, LEG_SQUARENESS)
            c, s = c * (outside if c > 0 else inside), s * (ahead if s > 0 else behind)
            points.append(along(middle, (c * fill, outer), (s * fill, front)))
        return points, sides

    def girth(self, way):
        """Half the way around the limb in meters, and how much broader than deep it is; toes and fingers are round."""
        for bone, length in enumerate(self.lengths):
            if way < length:
                _, front, rear, inner, outer = between(self.flesh[bone], way / length)
                whole = front + rear + inner + outer
                return pi / 4 * whole, (inner + outer - front - rear) / whole
            way -= length
        return 0.09, 0.0

    def side(self, way, around):
        """The outer side of the first bone in side view: x and z at a way down and around."""
        middle, front, outer, (ahead, behind, _, outside) = self.frame(0, way / self.lengths[0])
        s, c = bend(cos(pi * around), LEG_SQUARENESS), bend(sin(pi * around), LEG_SQUARENESS)
        x, _, z = along(middle, (c * outside, outer), (s * (ahead if s > 0 else behind), front))
        return x, z

    def beside(self, x, z):
        """The reverse, for the middle plane of the bone: meters down it, and how far aside, 1 at the flesh's edge."""
        (sx, _, sz), axis = self.joints[0], self.axes[0]
        flat = axis[0] ** 2 + axis[2] ** 2
        way = ((x - sx) * axis[0] + (z - sz) * axis[2]) / flat
        forward = ((x - sx) * -axis[2] + (z - sz) * axis[0]) / sqrt(flat)
        _, front, rear, _, _ = between(self.flesh[0], way / self.lengths[0])
        return way, forward / (front if forward > 0 else rear)

    def lines(self, x):
        """The lines of the hide on a cut of the trunk, from the back 0 to the belly 1.

        Beside the upper arm they run along its middle, its edges and the grooves beside them.
        """
        even = [j / COLUMNS for j in range(COLUMNS + 1)]
        near = smooth((x - 0.66) / 0.4) * (1 - smooth((x - 1.36) / 0.16))
        if not near:
            return even
        x = max(1.09, min(1.34, x))
        cut, (sx, _, sz), (ax, _, az) = between(STATIONS, x), self.joints[0], self.axes[0]
        lines = []
        for i, aside in enumerate((-1.4, -1.06, -0.84, -0.45, 0, 0.45, 0.84, 1.06, 1.4)):
            z = sz + (x - sx) * az / ax
            for _ in range(4):
                _, front, rear, _, _ = between(self.flesh[0], self.beside(x, z)[0] / self.lengths[0])
                z = sz + (aside * (front if aside > 0 else rear) * hypot(ax, az) + (x - sx) * az) / ax
            lines.append(min(0.78 + 0.022 * i, acos(bend(cut_level(cut, z), 4 / SQUARENESS)) / pi))
        low = lines[-1]
        lines = [lines[0] * j / 8 for j in range(8)] + lines + [low + (1 - low) * j / 3 for j in (1, 2, 3)]
        return mix(even, lines, near)

    def around(self, aside):
        """The way around a cut, 0 in front and 1 behind, of a point so far aside."""
        return acos(bend(max(-1.0, min(1.0, aside)), 4 / LEG_SQUARENESS)) / pi

    def cover(self, x, z):
        """The outer side of the first bone in side view: y at a place, how far down the bone and beyond its flesh."""
        axis, flat = self.axes[0], hypot(self.axes[0][0], self.axes[0][2])
        level, aside = self.beside(x, z)
        way = level
        for _ in range(3):  # The cuts lean, so a wide place lies a little further up in side view.
            _, front, rear, _, outer = between(self.flesh[0], way / self.lengths[0])
            out = outer * (1 - min(1.0, abs(aside)) ** LEG_SQUARENESS) ** (1 / LEG_SQUARENESS)
            way = level + out * axis[1] / flat
        off = max(0.0, abs(aside) - 1)
        side = self.joints[0][1] + way * axis[1] + out * flat - 1.5 * off * front
        return side, way, off * (front if aside > 0 else rear)


def cut_level(cut, z):
    """How high a place lies on a cut of the trunk: 1 at the back, 0 at the widest place, -1 at the belly."""
    _, back, belly, _, middle = cut
    return max(-1.0, min(1.0, (z - middle) / (back - middle if z > middle else middle - belly)))


def swell(y, over, blend):
    """The larger of two half widths with a rounded step between them."""
    t = clamp(0.5 + 0.5 * (over - y) / blend)
    return y + (over - y) * t + blend * t * (1 - t)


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
    return sum(rise * exp(-((((x - px) / rx) ** 2 + ((z - pz) / rz) ** 2) ** 2)) for px, pz, rx, rz, rise in FACE_FORMS)


# ------------------------------------------------------------------------------------------------------------ the hide


class Surface:
    def __init__(self, asset, bodies, directory):
        self.asset, self.bodies = asset, bodies
        self.origins = {}
        self.strips = []  # the triangles of the trunk between two of its cuts, for hide_side()

        def record_origin(node, parent=(0, 0, 0)):
            pos = tuple(a + float(b) for a, b in zip(parent, node.get("pos", "0 0 0").split()))
            self.origins[node.get("name")] = pos
            for child in node.findall("body"):
                record_origin(child, pos)

        record_origin(bodies["pelvis"])
        texture_dir = directory / "textures"
        texture_dir.mkdir(exist_ok=True)
        SubElement(asset, "texture", name="scale_field", type="2d", file="textures/hide.png")
        SubElement(asset, "material", name="dermis", texture="scale_field", specular=".12", shininess=".18")
        colors = {
            "orbit": (0.13, 0.11, 0.08),
            "iris": (0.57, 0.403, 0.187),
            "pupil": (0.052, 0.046, 0.034),
            "nostril": (0.208, 0.168, 0.115),
            "sole": (0.545, 0.462, 0.335),
            "claw": (0.302, 0.252, 0.181),
        }
        for name, c in colors.items():
            rgba = " ".join(f"{v:.3f}" for v in (*c, 1))
            SubElement(asset, "material", name=name, rgba=rgba, specular=".16", shininess=".18")
        o = self.origins
        self.leg = Limb(
            (o["l_thigh"], o["l_shin"], o["l_metatarsus"], o["l_foot"]),
            (HIP_FLESH + LEG_FLESH["thigh"], LEG_FLESH["shank"], LEG_FLESH["metatarsus"]),
            (0.11, 0.08),
            LEG_STRIP,
            1.0,
        )
        self.arm = Limb(ARM, ARM_FLESH, (0.095, 0.03), ARM_STRIP, 0.4)
        write_hide(texture_dir / "hide.png", (self.leg, self.arm))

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
        hip = smooth((way + 0.3) / 0.7)
        knee = smooth(0.5 + (way - self.leg.way(1, 0)) / 0.26)
        ankle = smooth(0.5 + (way - self.leg.way(2, 0)) / 0.14)
        return {
            "pelvis": 1 - hip,
            "l_thigh": hip * (1 - knee),
            "l_shin": knee * (1 - ankle),
            "l_metatarsus": ankle,
        }

    def foot_bones(self, point):
        """Shares of metatarsus and foot at a place around the bases of the toes."""
        x, _, z = minus(point, self.origins["l_foot"])
        toes = smooth(0.5 + (0.8 * max(0.0, x) - z) / 0.13)
        return {"l_metatarsus": 1 - toes, "l_foot": toes}

    def flank(self, x, z, whole=False):
        """The side of the trunk in side view: half width with the swelling over a limb, and how far the leg moves it.

        Where a limb has come out of the hide, the hide falls back to the side of the trunk, unless the whole form of
        trunk and arm is asked for.
        """
        cut = between(STATIONS, x)
        level, share = cut_level(cut, z), 0.0
        if abs(level) == 1:
            return 0.0, 0.0
        side = y = half_width(cut, level)
        if abs(x - self.leg.joints[0][0]) < 0.9:
            over, way, beyond = self.leg.cover(x, z)
            _, falls, gone = LEAVE
            y += (swell(y, over, 0.06) - y) * smooth((way + 0.5) / 0.4) * (1 - smooth((way - falls) / (gone - falls)))
            share = (1 - self.leg_bones(way)["pelvis"]) * (1 - smooth((way - 0.35) / 0.35))
            share *= (1 - smooth(beyond / 0.44)) * smooth(side / 0.25)
        if abs(x - self.arm.joints[0][0]) < 0.4:
            over, way, _ = self.arm.cover(x, z)
            rise = (swell(y, over, 0.035) - y) * smooth((way + 0.2) / 0.16)
            if not whole:
                _, meet, under = ARM_SEAM
                rise *= 1 - smooth((under - x) / 0.09)
                rise -= 0.0025 * smooth(rise / 0.01) * clamp((meet - x) / (meet - under))
            y += rise
        return y, share

    def trunk_point(self, x, column, whole=False):
        """A point of a cut of the body, and how far the leg moves it; columns run from the back 0 to the belly 1."""
        _, back, belly, _, middle = between(STATIONS, x)
        level = bend(cos(pi * column), SQUARENESS)
        z = middle + level * (back - middle if level > 0 else middle - belly)
        y, leg = self.flank(x, z, whole)
        return (x, round(y + relief(x, z) * smooth(y / 0.08), 3), round(z, 3)), leg

    def trunk_row(self, net, x, columns, spots=None):
        """One half cut of the body, with the swellings over thigh and upper arm."""
        base = smooth(0.5 + (x - self.origins["tail_base"][0]) / 0.7)
        tip = smooth(0.5 + (x - self.origins["tail_distal"][0]) / 0.6)
        points, bones = [], []
        # A cut with few corners holds less than the round form, so the tail gets that part more in width.
        turn = pi / (len(columns) - 1)
        fill = turn / sin(turn) if len(columns) < COLUMNS else 1.0
        for column in columns:
            (_, y, z), leg = self.trunk_point(x, column)
            points.append((x, round(y * fill, 4), z))
            bones.append(
                {
                    "l_thigh": leg,
                    "pelvis": base * (1 - leg),
                    "tail_base": (tip - base) * (1 - leg),
                    "tail_distal": (1 - tip) * (1 - leg),
                }
            )
        return net.row(points, [place(x, column) for column in spots or columns], bones)

    def breast(self, net, x, row):
        """Between the grooves under the two upper arms the hide lies on the trunk itself."""
        _, _, belly, half, middle = between(STATIONS, x)

        def under(y):
            return middle - (middle - belly) * (1 - min(1.0, y / half) ** SQUARENESS) ** (1 / SQUARENESS)

        _, side, low = net.points[row[-4]]
        for k, share, sag in ((-3, 0.68, 0.25), (-2, 0.34, 0.05)):
            z = under(share * side) - sag * (under(side) - low)
            net.points[row[k]] = (x, round(share * side, 3), round(z, 3))

    def head_point(self, x, y, z):
        """From the frame of the head in millimeters to the world."""
        ox, _, oz = self.origins["head"]
        dx, dz = (x - CONDYLE[0]) / 1000, (z - CONDYLE[1]) / 1000
        c, s = cos(SNOUT_DOWN), sin(SNOUT_DOWN)
        return ox + dx * c + dz * s, y / 1000, oz - dx * s + dz * c

    def body_hide(self):
        net = Net()

        def even(count):
            return [j / count for j in range(count + 1)]

        ox, _, oz = self.origins["tail_distal"]
        tip = (ox + TAIL_TIP[0], 0, oz + TAIL_TIP[2])
        rows = [net.row([tip], [place(tip[0], 0.5)], {"tail_distal": 1.0})]
        rows += [self.trunk_row(net, x, even(7)) for x in (-4.88, -4.72, -4.4, -4.0, -3.6, -3.2, -2.85, -2.5)]
        rows += [self.trunk_row(net, x, even(11)) for x in (-2.2, -1.95, -1.7, -1.45, -1.2, -1.0, -0.82)]
        trunk = even(COLUMNS)
        cuts = [self.skull_cut(cut) for cut in SKULL_CUTS]
        heads = [
            net.row(
                [self.head_point(*p) for p in cut],
                [place(HEAD_PLACE + snout(row[0]) / 1000, j / COLUMNS) for j in range(COLUMNS + 1)],
                {"pelvis": 1.0},
            )
            for row, cut in zip(SKULL_CUTS, cuts)
        ]
        middle = STATIONS[-1][4]
        first = [net.points[i][2] for i in heads[0]]
        nape = [(z - middle) / (first[0] - middle if z > middle else middle - first[-1]) for z in first]
        nape = [acos(bend(level, 4 / SQUARENESS)) / pi for level in nape]
        for x in (
            *(-0.66, -0.53, -0.42, -0.32, -0.23, -0.14, -0.05, 0.04, 0.13, 0.22, 0.31, 0.42, 0.53, 0.65, 0.77, 0.89),
            *(0.97, 1.04, 1.09, 1.135, *ARM_SEAM[::-1], 1.3, 1.34, 1.385, 1.44, 1.497),
            *(1.6, 1.69, 1.78, 1.87, 1.96, 2.05, 2.13),
        ):
            if -1 < x < -0.3 or 0.5 < x < 0.7:
                rows.append(self.trunk_row(net, x, even(15)))
                continue
            to_head, lines = smooth((x - 1.55) / 0.6), mix(self.arm.lines(x), nape, smooth((x - 1.55) / 0.6))
            rows.append(self.trunk_row(net, x, lines, mix(lines, trunk, to_head) if to_head else trunk))
            if 0.66 < x < 1.52:
                self.breast(net, x, rows[-1])
        holes = {}
        for rings, (r0, r1), (c0, c1), ((ox, oz), _, _) in (
            (self.eye_rings, (6, 12), (5, 7), OPENINGS[0]),
            (self.nostril_rings, (29, 32), (6, 8), OPENINGS[1]),
            (self.ear_rings, (0, 2), (7, 9), OPENINGS[2]),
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
                spots = []
                for x, _, z in points:
                    x, z = (ox, oz) if inside else (x, z)  # Inside it is as dark as in the middle.
                    spots.append(place(HEAD_PLACE + snout(x) / 1000, head_side(x, z)[1] / COLUMNS))
                nets.append(net.row([self.head_point(*p) for p in points], spots, {"pelvis": 1.0}))
            net.loft(nets)
        body = len(rows)
        rows += heads
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            first = len(net.faces)
            net.strip(a, b, holes.get(i, ()))
            if 0 < i < body - 1:
                corners = [[net.points[k] for k in face] for face in net.faces[first:]]
                self.strips.append((net.points[a[0]][0], net.points[b[0]][0], corners))
        front = [self.head_point(x, 0, z) for x, z in SNOUT]
        spots = [place(HEAD_PLACE + 0.722, j / COLUMNS) for j in range(COLUMNS + 1)]
        net.strip(rows[-1], net.row(front, spots, {"pelvis": 1.0}))
        net.mirrored(whole=True).write(self.asset, "axial_hide", "dermis", self.origins, 4)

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
            a, b = 20.5 * c - 5.6, (14.3 if s > 0 else 17) * s * (1 - 0.1 * c * c) - 1.5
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

    def hide_side(self, x, z):
        """Half width of the finished hide of the trunk at a place in side view, or 0 outside its outline."""
        side = 0.0
        for near, far, faces in self.strips:
            if near <= x <= far:
                for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in faces:
                    area = (bx - ax) * (cz - az) - (cx - ax) * (bz - az)
                    if area:
                        u = ((x - ax) * (cz - az) - (cx - ax) * (z - az)) / area
                        v = ((bx - ax) * (z - az) - (x - ax) * (bz - az)) / area
                        if u >= 0 and v >= 0 and u + v <= 1:
                            side = max(side, ay + u * (by - ay) + v * (cy - ay))
        return side

    def limb_rings(self, net, limb, cuts, bones):
        """Cuts of a limb: the uppermost lie just under the hide of the trunk, and the others come out of it."""
        rows, (rises, falls, _) = [], LEAVE
        for bone, share, count in cuts:
            way = limb.way(bone, share)
            points, sides = limb.ring(bone, share, count)
            lift = 1.0 if limb is self.leg else 1 - smooth((way - 0.14) / 0.08)
            for j, ((x, y, z), (_, out)) in enumerate(zip(points, sides)):
                y += relief(x, z) * lift * smooth(2 * out)
                if bone == 0 and limb is self.leg:
                    hide = self.hide_side(x, z)
                    if way < rises:
                        y = min(y, hide - 0.001 - 0.01 * (1 - way / rises))
                    else:  # Where both lie close together the limb follows the hide, so its beginning does not show.
                        near = max(0.0, min(0.006, hide + 0.0015 - y))
                        y += near * smooth(3 * out) * (1 - smooth((way - falls) / 0.2))
                points[j] = tuple(round(v, 3) for v in (x, y, z))
            rows.append(net.row(points, [limb.place(way, around) for around, _ in sides], bones(way)))
        return rows

    def legs(self):
        net, leg = Net(), self.leg
        cuts = [(0, s, 20) for s in (0.12, 0.23, 0.34, 0.45, 0.57, 0.68, 0.78, 0.87, 0.95)]
        cuts += [(1, s, 20) for s in (0.02, 0.08, 0.15, 0.23, 0.32, 0.42, 0.52)]
        cuts += [(1, s, 16) for s in (0.62, 0.72, 0.81, 0.875, 0.93, 0.97)]
        cuts += [(2, s, 16) for s in (0.0, 0.06, 0.13, 0.21)] + [(2, 0.32, 20)]
        rows = [net.row([leg.frame(0, 0.04)[0]], [leg.place(0.03, 0.5)], self.leg_bones(0.03))]
        rows += self.limb_rings(net, leg, cuts, self.leg_bones)
        self.foot(net, rows)
        self.both(net, "hindlimb_hide", "dermis")

    def foot(self, net, rows):
        """The lower end of the leg: metatarsus, heel, and the roots of the toes in the gaps between its lines."""
        bx, by, bz = self.origins["l_foot"]
        end = self.leg.way(2, 1) + bz
        rows += [self.foot_ring(net, z) for z in (0.268, 0.24, 0.212, 0.183, 0.158, 0.132)]
        lines = []
        for i, (*sides, x, y, z) in enumerate(FOOT):
            places = *zip(sides[::2], sides[1::2], (107, 78, 45)), (x, y, z)
            points = [(round(bx + x / 1000, 4), round(by + y / 1000, 4), z / 1000) for x, y, z in places]
            spots = [self.leg.place(end - z, min(i, 20 - i) / 10) for _, _, z in points]
            lines.append(net.row(points, spots, [self.foot_bones(p) for p in points]))
        # The first toe grows out of the gap between lines 12 and 14 and the third and the last of the level cuts.
        ridge = rows[-4:]
        gap = [ridge[0][13], *(row[14] for row in ridge), ridge[-1][13], *(row[12] for row in ridge[::-1])]
        net.loft(rows[:-3])
        for a, b in zip(ridge, ridge[1:]):
            net.strip(a + a[:1], b + b[:1], (12, 13))
        net.loft([rows[-1], [line[0] for line in lines]])
        self.first_toe(net, gap)
        for level in range(3):
            net.strip(*([line[k] for line in lines[6:15]] for k in (level, level + 1)))
        # Under the foot the skin runs over a hollow to the lower side of the heel.
        px, py = HEEL_PAD[0][:2]
        spots = [self.leg.place(end - 0.004, min(i, 20 - i) / 10) for i in range(20)]
        rings, foot = [[line[-1] for line in lines]], {"l_foot": 1.0}
        for inward, rise in ((0.7, 0.012), (1, 0)):
            points = []
            for *_, x, y, z in FOOT:
                dx, dy = x / 1000 - px, y / 1000 - py
                far = hypot(dx, dy)
                out, deep = far + (0.044 - far) * inward, rise * smooth((far - 0.075) / 0.035)
                points.append(
                    (bx + px + dx * out / far, by + py + dy * out / far, mix((z / 1000,), (0.004,), inward)[0] + deep)
                )
            rings.append(net.row(points, spots, foot))
        net.loft([*rings, net.row([(bx + px, by + py, 0.001)], [self.leg.place(end, 0.8)], foot)])
        for toe, first in ((2, 14), (3, 18), (4, 22)):
            a, b, c, d, e = (lines[(first + i) % 20] for i in range(5))
            rows, spots, side = self.toe_cuts(toe, INSTEP, CREASE[toe] + 1, 1)
            self.tube(
                rows, side, self.foot_bones, 12, 2.2, spots, net, [c[0], d[0], *e, d[-1], c[-1], b[-1], *a[::-1], b[0]]
            )

    def foot_ring(self, net, z):
        """A level cut of the metatarsus from the front over the outer side; it swells over the roots of the toes."""
        base = self.origins["l_foot"]
        share = 1 - (z - base[2]) / -METATARSUS[2]
        _, ahead, behind, inside, outside = between(LEG_FLESH["metatarsus"], share)
        middle, turn = (1 - share) * -METATARSUS[0], smooth((0.3 - z) / 0.19)
        cover = {1: 0.0, **dict.fromkeys(TOES, 0.002)}
        points = []
        for i, (x, y, *_) in enumerate(FOOT):
            # The lines are evenly spread at the ankle and turn toward their places at the toes.
            level = TAU * i / 20
            angle = level + turn * ((atan2(y, x + 6.5) - level + pi) % TAU - pi)
            dx, dy = cos(angle), sin(angle)
            a, b = dx / (ahead if dx > 0 else behind), dy / (outside if dy > 0 else inside)
            whole = reach = (abs(a) ** 2.2 + abs(b) ** 2.2) ** (-1 / 2.2)
            for toe, lift in cover.items():
                if toe == 1 or dx > -0.4:
                    steps = (whole - 0.02 + 0.004 * step for step in range(20))
                    far = max((r for r in steps if self.in_toe(toe, middle + r * dx, r * dy, z)), default=0)
                    reach = swell(reach, far + lift, 0.012)
            points.append(tuple(round(v, 3) for v in (base[0] + middle + reach * dx, base[1] + reach * dy, z)))
        spots = [self.leg.place(self.leg.way(2, 1) + base[2] - z, min(i, 20 - i) / 10) for i in range(20)]
        return net.row(points, spots, [self.foot_bones(p) for p in points])

    @staticmethod
    def in_toe(toe, x, y, z):
        """Whether a place at height z, given from the base of the middle toe, lies in the root of a toe."""
        if toe == 1:
            for (a, thin), (b, thick) in zip(FIRST_TOE_ROOT, FIRST_TOE_ROOT[1:]):
                t = (z - SOLE + METATARSUS[2] - a[2]) / (b[2] - a[2])
                if 0 <= t <= 1:
                    mx, my, _ = mix(a, b, t)
                    return z > 0.2 and hypot(x + METATARSUS[0] - mx, y - my) < thin + (thick - thin) * t
            return False
        start, end, _ = TOES[toe]
        way = unit(minus(end, start))
        aside, ahead = (
            abs((y - start[1]) * way[0] - (x - start[0]) * way[1]),
            (x - start[0]) * way[0] + (y - start[1]) * way[1],
        )
        above = None
        for half, top, high, low, deep in TOE_CUTS[toe]:
            f = 0.42 + 0.58 * max(0.0, 1 - (aside / half) ** 2.2) ** (1 / 2.2)
            here = low + (top - low) * f, deep + (high - deep) * f
            if above and here[1] <= z <= above[1]:
                return aside < half and ahead < above[0] + (here[0] - above[0]) * (above[1] - z) / (above[1] - here[1])
            above = here
        return False

    def tube(self, rows, side, bones, count, power=2.0, spots=None, net=None, start=None):
        """A closed loft around a curved line: middle, half width along side, reach up and down; ends are points.

        A row may name its own way up, for a cut that leans.  Places in the picture count for a whole cut, and the
        shares of the bones for the whole tube, unless they come from a function of the place.  In a net that is given
        the tube grows out of a ring of its points instead of beginning in a point.
        """
        net, rings, fixed = net or Net(), [start] if start else [], isinstance(bones, dict)
        for i, (middle, half, up, down, *rise) in enumerate(rows):
            limb, way = (spots[0], spots[1][i]) if spots else (None, 0)
            if not half:
                rings.append(net.row([middle], limb and [limb.place(way, 0.5)], bones if fixed else [bones(middle)]))
                continue
            axis = unit(minus(rows[min(i + 1, len(rows) - 1)][0], rows[max(i - 1, 0)][0]))
            above = rise[0] if rise else unit(cross(axis, side))
            points, places = [], []
            for j in range(count):  # from the upper side toward side
                c, s = sin(TAU * j / count), cos(TAU * j / count)
                places.append(limb.place(way, acos(s) / pi) if limb else (0, 0))
                c, s = bend(c, power), bend(s, power)
                points.append(along(middle, (c * half, side), (s * (up if s > 0 else down), above)))
            rings.append(net.row(points, places, bones if fixed else [bones(p) for p in points]))
        net.loft(rings)
        return net

    def lean_cut(self, start, way, half, top, high, low, deep, waist=0.42):
        """A cut through a toe between a point of its back and one of its sole, each by way and height."""
        bx, by, _ = self.origins["l_foot"]
        under = bx + start[0] + low * way[0], by + start[1] + low * way[1], deep
        over = bx + start[0] + top * way[0], by + start[1] + top * way[1], high
        tall = size(minus(over, under))
        return mix(under, over, waist), half, (1 - waist) * tall, waist * tall, unit(minus(over, under))

    def toe_cuts(self, toe, first, last, ahead):
        """Cuts first to last of a toe with a point 80 mm beyond one end, their places in the picture, and its side.

        Skins of the toes meet in a crease.  Each runs on into the other as a slim cone, so that no edge shows there.
        """
        start, end, _ = TOES[toe]
        way = unit(minus(end, start))
        cuts = TOE_CUTS[toe][first:last]
        rows, ways = [self.lean_cut(start, way, *row) for row in cuts], [1.8 + (row[1] + row[3]) / 2 for row in cuts]
        k = -1 if ahead > 0 else 0
        cone = (along(rows[k][0], (0.08 * ahead, (*way, 0))), 0, 0, 0), ways[k] + 0.08 * ahead
        if ahead > 0:
            rows, ways = [*rows, cone[0]], [*ways, cone[1]]
        else:
            rows, ways = [cone[0], *rows], [cone[1], *ways]
        return rows, (self.leg, ways), (-way[1], way[0], 0.0)

    def toes(self):
        bx, by, _ = self.origins["l_foot"]
        bones = {"l_foot": 1.0}
        for toe, (_, end, _) in TOES.items():
            rows, (leg, ways), side = self.toe_cuts(toe, CREASE[toe], None, -1)
            rows.append((along(rows[-1][0], (0.008, cross(side, (0, 0, 1)))), 0, 0, 0))
            net = self.tube(rows, side, self.foot_bones, 12, 2.2, (leg, [*ways, ways[-1] + 0.01]))
            self.both(net, f"digit_{toe}", "dermis")
            tip, length, half = TOE_CLAWS[toe]
            way = unit(minus(tip, end))
            side = (-way[1], way[0], 0.0)
            rows = [
                self.lean_cut(tip, way, half * wide, -share * length, top, -share * length, low, 0.35)
                for share, wide, top, low in TOE_CLAW_CUTS
            ]
            rows.insert(0, (along(rows[0][0], (-0.01, (*way, 0))), 0, 0, 0))
            rows.append(((bx + tip[0], by + tip[1], 0.005), 0, 0, 0))
            self.both(self.tube(rows, side, bones, 10), f"ungual_{toe}", "claw")
        # The skin of the heel hides this cushion but for its lower side.
        px, py = HEEL_PAD[0][:2]
        self.oval("l_foot", "plantar_hide", "sole", (px - 0.004, py, -SOLE + 0.02), (0.046, 0.052, 0.02))
        ankle = self.origins["l_metatarsus"]
        claw, tip = (along(ankle, (1, spot)) for spot in (FIRST_TOE[1], FIRST_TOE_TIP))
        bones = {"l_metatarsus": 1.0}
        self.both(self.tube(*self.first_toe_cuts(False)), "hallux_hide", "dermis")
        way = unit(minus(tip, claw))
        side = unit(cross((0.5, -0.7, 0.3), way))
        end = along(tip, (0.009, way))
        rows = [
            (along(claw, (-0.004, way)), 0, 0, 0),
            (along(claw, (0.002, way)), 0.0105, 0.0135, 0.012),
            (mix(claw, end, 0.3), 0.0105, 0.0145, 0.0115),
            (mix(claw, end, 0.58), 0.0085, 0.0118, 0.0075),
            (mix(claw, end, 0.83), 0.0046, 0.0064, 0.0035),
            (end, 0, 0, 0),
        ]
        self.both(self.tube(rows, side, bones, 8), "hallux_claw", "claw")

    def first_toe(self, net, gap):
        """The root of the first toe: it comes out of the inner side of the metatarsus and hangs free."""
        self.tube(*self.first_toe_cuts(True), net, gap)

    def first_toe_cuts(self, root):
        """What tube() needs for the root of the first toe or for its end; like the other toes both meet in a crease."""
        base, claw = (along(self.origins["l_metatarsus"], (1, spot)) for spot in FIRST_TOE)
        way = unit(minus(claw, base))
        side = unit(cross(way, cross((1, 0, 0), way)))
        middle, ways = mix(base, claw, 0.45), [1.62, 1.665]
        rows = [(base, 0.0255, 0.0255, 0.0255), (middle, 0.0195, 0.0195, 0.0205)]
        if root:
            rows, ways = [*rows, (mix(base, claw, 1.0), 0, 0, 0)], [*ways, 1.7]
        else:
            rows = [(base, 0, 0, 0), rows[1], (claw, 0.0175, 0.0205, 0.02)]
            rows += [(along(claw, (0.01, way)), 0.0145, 0.0165, 0.017), (along(claw, (0.012, way)), 0, 0, 0)]
            ways = [*ways, 1.7, 1.71, 1.715]
        return rows, side, {"l_metatarsus": 1.0}, 10, 2.0, (self.leg, ways)

    def arms(self):
        net, arm = Net(), self.arm
        bones = {"pelvis": 1.0}
        rows = [net.row([arm.frame(0, 0.02)[0]], [arm.place(0.03, 0.5)], bones)]
        for x, sunk in zip(ARM_SEAM, (0.003, 0, 0)):
            # Its outer side has the points of the hide, from the groove below the arm to the one above it.
            points = [self.trunk_point(x, column, True)[0] for column in arm.lines(x)[16:7:-1]]
            below, above, (way, _) = points[0], points[-1], arm.beside(x, points[4][2])
            inside = arm.joints[0][1] + way * arm.axes[0][1] - 0.04
            # In the grooves it dips under the hide, which faces downward in the lower one.
            points = [(px, py - (0.005 if j in (0, 8) else sunk), pz) for j, (px, py, pz) in enumerate(points)]
            points[0] = x, points[0][1], points[0][2] + 0.004
            for j in range(1, 8):
                z = above[2] + (below[2] + 0.006 - above[2]) * (1 - cos(pi * j / 8)) / 2
                points.append((x, below[1] - 0.015 + (inside - below[1]) * sin(pi * j / 8), z))
            places = [arm.beside(px, pz) for px, _, pz in points]
            rows.append(net.row(points, [arm.place(way, arm.around(aside)) for way, aside in places], bones))
        cuts = [(0, s, 16) for s in (0.75, 0.86, 0.94)]
        cuts += [(1, s, 14) for s in (0.0, 0.08, 0.18, 0.31, 0.49, 0.67, 0.84)]
        cuts += [(2, s, 16) for s in (0.0, 0.18, 0.33, 0.6, 0.88)]
        rows += self.limb_rings(net, arm, cuts, lambda way: bones)
        # Below the third cut of the palm the thumb grows out of its front, below the last one the two other fingers out
        # of its end, with a point of skin between them.
        a, b, c = rows[-3:]
        net.loft(rows[:-2])
        net.strip(a[2:15], b[2:15])
        net.strip(b[2:15], c[2:15])
        web = net.row([mix(net.points[c[5]], net.points[c[11]], 0.5)], [arm.place(arm.way(2, 0.88), 0.6)], bones)
        gaps = {
            1: [b[2], c[2], c[1], c[0], c[15], c[14], b[14], a[14], a[15], a[0], a[1], a[2]],
            2: [*c[3:6], *web, *c[11:], *c[:3]],
            3: [*c[6:12], *web, c[5]],
        }
        wrist = ARM[2]
        for finger, (*joints, (tip, root, middle, wide)) in FINGERS.items():
            claw = joints[-1]
            chord = minus(tip, claw[0])
            length = size(chord)
            way = unit(minus(claw[0], joints[-2][0]))
            side = unit(cross(way, chord))
            back = cross(unit(chord), side)  # the outer side of the curve
            horn = []
            for share, rise, deep, half in (
                (0.02, 0.012, 0.62 * root, 1.0),
                (0.12, 0.07, 0.97 * root, 1.3),
                (0.26, 0.13, 0.5 * (root + middle), 1.2),
                (0.42, 0.155, 1.1 * middle, 1.08),
                (0.59, 0.148, 0.87 * middle, 0.9),
                (0.76, 0.1, 0.57 * middle, 0.62),
                (0.9, 0.048, 0.28 * middle, 0.34),
            ):
                horn.append((along(claw[0], (share, chord), (rise * length, back)), half * wide, deep, deep))

            def between_joints(p, q, share):
                return mix(p[0], q[0], share), *mix(p[1:], q[1:], share)

            def places(rows):
                return arm, [arm.way(2, 0) + size(minus(row[0], wrist)) for row in rows]

            # Down to a crease before its last joint the finger belongs to the arm; there two slim cones overlap.
            crease = between_joints(joints[-2], claw, 0.55)
            start = between_joints(*joints[:2], 0.4) if finger == 1 else joints[0]
            rows = [(p, half, up, up) for p, half, up in (start, *joints[1:-1], crease)]
            rows.append((along(claw[0], (0.02, way)), 0, 0, 0))
            count = 8 if finger == 3 else 10
            self.tube(rows, side, bones, count, 2.0, places(rows), net, gaps[finger])
            rows = [(mix(joints[-2][0], crease[0], -0.4), 0, 0, 0)]
            rows += [(p, half, up, up) for p, half, up in (crease, claw)]
            # The skin swells over the root of the horn and dips under it at its edge.
            half, deep = 1.3 * wide, 0.98 * root
            fold = along(claw[0], (0.068, chord), (0.041 * length, back))
            lean = unit(along(back, (-0.45, unit(chord))))
            rows.append((fold, half + 0.003, deep + 0.001, deep + 0.001, lean))
            fold = along(fold, (0.067, chord), (0.039 * length, back))
            rows.append((fold, half - 0.001, deep - 0.003, deep - 0.003, lean))
            rows.append((mix(claw[0], fold, 0.3), 0, 0, 0))
            self.both(self.tube(rows, side, bones, count, 2.0, places(rows)), f"finger_{finger}", "dermis")
            horn.insert(0, (claw[0], 0, 0, 0))
            horn.append((tip, 0, 0, 0))
            # With as many corners as the finger both meet in a clean line.
            self.both(self.tube(horn, side, bones, count), f"hand_claw_{finger}", "claw")
        self.both(net, "forelimb_hide", "dermis")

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
        for name, material, ((x, z), (long, wide), slope) in (("naris", "nostril", NOSTRIL), ("ear", "nostril", EAR)):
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
