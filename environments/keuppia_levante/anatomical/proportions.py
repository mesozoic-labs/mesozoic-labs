"""The proportions of the animal in one table, read by the simulated body (build.py) and the drawn one (surface.py).

One flattened fossil, the holotype, gives the lengths of the body and of the arms and shows four pairs of arms. The
width of the living body is estimated from its width on the stone, the size and the place of the eyes from the pressed
eye capsules and the width of the head. The height of the body is chosen after living octopuses, and so is the way it
holds its funnel. test_keuppia_proportions.py names the sources and holds the model to their ranges.

Millimeters in the frame of the arm crown: +x points away from the mantle, +y to the animal's left and +z up. The animal
sits with its mouth down and its arms spread flat. Stretched out, it measures 316 mm: 112 from the rear end to the eyes,
16 from there to the mouth and 188 of arm. In this pose the head bends down over the mouth, so that the rear end and the
tip of the straight arm lie only 299 mm apart along x.
"""

from math import cos, radians, sin

#: The middle of the ring on which the arms stand.
MOUTH = (-14.0, 0.0, 0.0)

#: Mantle and head together, as one ellipsoid. Its rear end lies 112 mm behind the eyes. In the stretched animal the
#: mouth lies 16 mm in front of the eyes. With the head bent down, the axis of the body runs about as far above it. The
#: belly lies on the two hind arms: the first three links of arm3 and arm4 reach up to 6.2 mm into the ellipsoid.
BODY_CENTER = (-64.0, 0.0, 15.0)
BODY_SEMI_AXES = (64.0, 25.0, 21.0)

#: The drawn skin of mantle and head in upright sections: x, half width, lower z and upper z. From the rear end to the
#: eyes these are the widths and heights of the living body as the evidence estimates them, laid round the axis of the
#: ellipsoid. In front of the eyes the head closes in a round dome over the arms. That dome is chosen.
BODY_SECTIONS = (
    (-128, 0.1, 14.8, 15.2),
    (-127.5, 4.4, 11.3, 18.7),
    (-126.5, 8.2, 8.1, 21.9),
    (-125, 11.1, 5.7, 24.3),
    (-122, 14.8, 2.6, 27.4),
    (-118, 17.7, 0.1, 29.9),
    (-113, 19.8, -1.7, 31.7),
    (-106, 22.0, -3.5, 33.5),
    (-98, 23.9, -5.1, 35.1),
    (-88, 25.0, -6.0, 36.0),
    (-78, 24.3, -5.4, 35.4),
    (-68, 22.7, -4.1, 34.1),
    (-58, 20.9, -2.6, 32.6),
    (-48, 19.6, -1.5, 31.5),
    (-40, 19.0, -1.2, 31.2),
    (-32, 18.2, -0.6, 30.6),
    (-24, 17.7, -0.3, 30.3),
    (-15.6, 18.2, -0.7, 30.7),
    (-12, 17.8, -0.6, 30.0),
    (-8, 16.3, 0.0, 28.0),
    (-4.5, 13.8, 1.1, 24.9),
    (-1.5, 10.2, 3.2, 20.8),
    (0.4, 6.1, 6.0, 16.6),
    (1.2, 2.8, 8.6, 13.4),
    (1.4, 0.3, 10.8, 11.2),
)

#: Center of the left eyeball, 8 mm above the axis of the body, and its diameter. The right eye mirrors it. Estimated.
EYE_CENTER = (-15.6, 13.0, 23.0)
EYE_BALL_MM = 15.0
#: The eyes look sideways and a little upward. Chosen.
GAZE = radians(10)
#: Width and height of the opening in the skin. Estimated.
EYE_OPENING = (10.5, 8.0)
#: The pupil is a level bar with wider ends: its width, its height in the middle and at the ends. Estimated.
PUPIL = (7.2, 1.2, 2.3)

#: The funnel lies beside the head on the animal's right, as a sitting octopus may hold it. x, y and z of its middle,
#: half width and half height, from the mantle to the tip. The skin round it is 0.9 mm thick. Chosen.
FUNNEL = (
    (-38, -9.0, 9.0, 7.6, 4.8),
    (-32.5, -14.2, 9.6, 7.5, 4.8),
    (-27, -18.2, 10.2, 6.9, 4.8),
    (-21.5, -21.4, 10.8, 6.0, 4.7),
    (-16, -23.9, 11.4, 5.1, 4.6),
    (-10.7, -25.9, 12.0, 4.5, 4.5),
)
FUNNEL_WALL_MM = 0.9

#: Semi-axes of the ring along x and y, and the place of each arm on it in degrees from the front toward the left. The
#: arms are counted from the back of the animal to its belly: arm0 to arm3 are the left arms I to IV, arm4 to arm7 the
#: right arms IV to I. The fossil shows the pairs. The ring and the even spacing are chosen.
ARM_RING = (14.0, 18.0)
ARM_ANGLES = (22.5, 67.5, 112.5, 157.5, -157.5, -112.5, -67.5, -22.5)

#: All eight arms are alike. From the first joint to the tip they measure 172 mm, from the mouth 187 (pairs I and IV)
#: or 189 mm (II and III).
ARM_LENGTH_MM = 172.0
#: They taper evenly from the root to a tenth of its radius at the tip. Their thickness is estimated.
ROOT_RADIUS_MM = 5.0
TAPER = 0.90
#: The drawn arms are a little flatter on the side of the suckers: height of the section below and above the middle
#: line, as shares of the radius. Estimated from living octopuses.
ARM_BELOW, ARM_ABOVE = 0.90, 1.03

#: Two rows of suckers line the lower side of each arm. Distance from the mouth and diameter, for an arm that measures
#: 188 mm from there. Estimated, sizes 30% either way.
SUCKERS = (
    (8, 3.75),
    (18.6, 4.94),
    (27.8, 4.56),
    (37, 4.1),
    (46, 3.7),
    (55, 3.3),
    (65, 2.8),
    (74, 2.45),
    (83, 2.2),
    (92, 2.0),
    (101, 1.8),
    (120, 1.55),
    (147, 1.15),
    (166, 0.85),
    (184, 0.35),
)
SUCKER_ARM_MM = 188.0
#: The first sucker of each row stands on the middle line of the arm, this far from the mouth. Chosen.
FIRST_SUCKERS = (8.0, 12.34)
#: From here on the rows stand side by side. This is the place of the second sucker in the first row. Chosen.
SUCKER_ROWS_START = 17.3
#: From the middle of one sucker to the next in its row, in diameters, and how far the second row lags behind the
#: first, as a share of this distance. Estimated. So is the number of suckers, which follows from sizes and spacing.
SUCKER_SPACING, SUCKER_SHIFT = 1.2, 0.33
SUCKERS_PER_ROW = 98
#: Distance of a stalk from the middle line of the arm, in diameters, and how far it leans outward. Estimated.
SUCKER_ASIDE, SUCKER_LEAN = 0.435, radians(12)
#: Height of the rim over the arm, in diameters. Chosen. The evidence allows 0.4 to 1.0 and prefers 0.65. The model stays
#: lower, because the suckers of an arm that lies on the deck sink into it, the high ones deeper.
SUCKER_HEIGHT = 0.50


def arm_root(arm: int) -> tuple[float, float, float]:
    """The first joint of an arm on the ring round the mouth."""
    angle = radians(ARM_ANGLES[arm])
    return MOUTH[0] + ARM_RING[0] * cos(angle), MOUTH[1] + ARM_RING[1] * sin(angle), MOUTH[2]


def arm_radius_mm(distance: float) -> float:
    """Radius of an arm at a distance from its first joint."""
    return ROOT_RADIUS_MM * (1.0 - TAPER * distance / ARM_LENGTH_MM)
