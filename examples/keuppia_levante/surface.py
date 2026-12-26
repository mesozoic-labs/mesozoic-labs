"""The drawn skins of the octopus: mantle, head, eyes, funnel, arms and suckers.

The simulated links carry the mass and stay hidden. These skins have no mass and bend with the links. The proportions of
the animal stand in proportions.py. The shapes in this file, such as the lids, the lips, the fillets and the profile of a
sucker, and all colors are chosen after living octopuses.

Mantle, head and the bases of the arms are one closed surface, so that the arms grow out of the head and melt into each
other. A little way out each arm goes on as a skin of its own. Over the few millimeters that they share, both surfaces
have the same shape, color and bones, so that the change does not show. The belly lies on the bases of the two hind arms.
Both surfaces take one darker tone along that crease. When these two arms bend down much farther than in the tabletop
trial or in the swimmer, a small flap of stretched skin shows between them and the belly.

Millimeters in the frame of the arm crown. Everything is drawn on the resting animal, with the curl of its arms.
"""

from itertools import product
from math import cos, pi, sin
from xml.etree import ElementTree as ET

import numpy as np

from environments.shared.skin_builder import SkinBuilder, format_vector

from .mesh import circle, cut, onto, polygonize, rings, settle, sew, slope, triangles
from .proportions import (
    ARM_ABOVE,
    ARM_ANGLES,
    ARM_BELOW,
    ARM_LENGTH_MM,
    BODY_SECTIONS,
    EYE_BALL_MM,
    EYE_CENTER,
    EYE_OPENING,
    FIRST_SUCKERS,
    FUNNEL,
    FUNNEL_WALL_MM,
    GAZE,
    MOUTH,
    PUPIL,
    SUCKER_ARM_MM,
    SUCKER_ASIDE,
    SUCKER_HEIGHT,
    SUCKER_LEAN,
    SUCKER_ROWS_START,
    SUCKER_SHIFT,
    SUCKER_SPACING,
    SUCKERS,
    SUCKERS_PER_ROW,
    arm_radius_mm,
)

# A single gradient stores the local dark-to-light pigment mixture at each vertex.
# As in the dinosaur surfaces, all color and skin weights travel inside the MJCF.
PALETTE = {
    "mantle": ((0.245, 0.092, 0.075), (0.89, 0.67, 0.52)),
    "cup": ((0.29, 0.115, 0.095), (0.96, 0.78, 0.67)),
    "iris": ((0.12, 0.076, 0.057), (0.76, 0.56, 0.30)),
    "eye": ((0.018, 0.015, 0.012), (0.14, 0.10, 0.087)),
    "glint": ((0.56, 0.41, 0.20), (1.0, 1.0, 0.98)),
}

CROWN = "arm_crown"
EYE = np.array(EYE_CENTER)
#: Axes of the left eye: level toward the arms, up, and the way it looks.
EYE_AXES = np.array([[1, 0, 0], [0, -sin(GAZE), cos(GAZE)], [0, cos(GAZE), sin(GAZE)]])
#: Half a millimeter of skin covers the eyeball.
EYE_DOME_MM = EYE_BALL_MM / 2 + 0.5
#: The lids are a soft fold round the opening, from the skin of the head down to the eyeball: millimeters beyond the
#: opening, height over the skin, and how much darker the fold is. Every ring of them has the same number of points.
LIDS = (
    (3.6, 0, 0),
    (3.0, 0.03, 0),
    (2.5, 0.07, 0),
    (2.0, 0.13, 0),
    (1.55, 0.20, 0),
    (1.15, 0.27, 0),
    (0.8, 0.32, 0.02),
    (0.45, 0.31, 0.06),
    (0.17, 0.17, 0.13),
    (0.02, -0.1, 0.24),
    (0, -0.5, 0.36),
    (0, -1.3, 0.38),
)
LID_POINTS = 40
#: The light on the wet eye is one small bright spot over the pupil. Its middle toward the arms and up, and its radius.
HIGHLIGHT = (1.7, 1.75, 0.62)
#: Distance between the points of the body's skin.
GRID_MM = 1.2
#: The body's skin ends inside the free skin of each arm. Distance from the first joint to the place where the two cross,
#: and to the place where the body's skin begins to close, the length of its cap, and how far the hidden skin lies under
#: the visible one. The two cross at a shallow angle.
SEAM_MM, STUB_MM, STUB_CAP_MM, DIP_MM = 8.0, 10.5, 2.5, 0.12
#: The same three places on the funnel, counted in stretches of its table.
FUNNEL_SEAM, FUNNEL_STUB, FUNNEL_CAP = 2.3, 2.8, 0.5
#: Width of the fillets between neighboring arms, between the arms and the head, and round the eyes.
ARM_FILLET_MM, HEAD_FILLET_MM, EYE_FILLET_MM = 1.2, 8.0, 6.0
#: The muscle on which the arms stand: height of its middle over the mouth and semi-axes. The fillet between it and the
#: head stays narrow. A wide one makes the head broader behind the eyes, where the fossil has its narrowest place.
CROWN_DISC, DISC_FILLET_MM = (5.0, 17.0, 18.5, 9.5), 5.0
#: Where the belly lies on an arm, both skins run into one darker tone: the distances from the crease between which the
#: shade fades, and its tone. More than 45 mm from the first joint the belly comes near no arm.
CREASE_MM, CREASE_TONE, CREASE_END_MM = (0.5, 3.5), 0.38, 45.0
#: Height of the flat floor round the mouth.
FLOOR_MM = -4.7
#: Two corners of a box round mantle, head and arm bases.
BODY_BOX = np.array([(-131.0, -37.2, -9.0), (17.0, 37.2, 39.0)])
#: Half sections of a sucker, simpler the smaller it is: smallest diameter in millimeters, points round it, then rows of
#: radius, depth below the rim, both in diameters, and tone. The first row is the foot of the stalk, the last one the
#: dark hole in the middle.
SUCKER_SHAPES = (
    (
        3.0,
        14,
        (
            (0.42, 0.50, 0.42),
            (0.40, 0.27, 0.52),
            (0.495, 0.08, 0.72),
            (0.455, 0.0, 0.92),
            (0.37, 0.09, 0.84),
            (0.17, 0.22, 0.72),
            (0.0, 0.34, 0.10),
        ),
    ),
    (
        1.7,
        9,
        (
            (0.42, 0.50, 0.42),
            (0.40, 0.27, 0.52),
            (0.5, 0.06, 0.75),
            (0.42, 0.0, 0.92),
            (0.17, 0.20, 0.74),
            (0.0, 0.30, 0.10),
        ),
    ),
    (0.9, 7, ((0.42, 0.50, 0.46), (0.5, 0.06, 0.73), (0.39, 0.0, 0.92), (0.0, 0.2, 0.36))),
    (0.0, 5, ((0.42, 0.50, 0.50), (0.49, 0.0, 0.86), (0.0, 0.12, 0.44))),
)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def smooth(start, end, x):
    """A share that rises from 0 to 1 between two places."""
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def join(a, b, width):
    """Distance from the nearer of two surfaces, with a fillet where the distances differ by less than a width."""
    return np.minimum(a, b) - np.maximum(width - abs(a - b), 0) ** 2 / (4 * width)


def lid_angle(across, up):
    """Angle at the middle of the eyeball between the line of sight and the edge of the opening in one direction."""
    wide, high = EYE_OPENING
    return np.arcsin(0.5 / np.hypot(across / wide, up / high) / EYE_DOME_MM)


def eye_ring(spokes):
    """Directions across and up round the left eye, counterclockwise as seen from outside, with the arms at the left."""
    c, s = circle(spokes)
    return np.stack([c, -s], axis=1)


def mottling(x, y, z, seed=0.0):
    """A warped field of broad reddish patches over finer broken chromatophore markings."""
    a = 0.12 * x + 1.40 * np.sin(0.11 * y + seed) + 0.65 * np.sin(0.21 * z)
    b = 0.16 * y + 0.065 * x + 1.15 * np.cos(0.17 * z + seed)
    return (
        0.14 * np.sin(a) * np.cos(b)
        + 0.085 * np.sin(1.9 * a + 1.3 * b) * np.sin(0.38 * z - a)
        + 0.045 * np.sin(0.61 * x + 0.46 * y + 1.4 * np.sin(0.37 * z)) * np.cos(0.51 * z - 0.31 * x)
        + 0.026 * np.sin(1.13 * x + 0.93 * y - 0.85 * z)
    )


def pigment(points, rise, spots=0.0):
    """Tone of mantle, head and funnel: a dark back over a pale belly, under broad patches.

    The rise is the upward part of the skin's direction, from -1 below to 1 on the back.
    """
    return 0.54 - 0.18 * rise + (mottling(*points.T) + spots) * (0.50 + 0.50 * np.maximum(rise, 0))


class RestingSkin(SkinBuilder):
    """Surfaces drawn on the resting animal. Each bone is bound where it lies and as it points in that pose."""

    def __init__(self, xml: str) -> None:
        self.headings: dict[str, float] = {}
        super().__init__(xml)

    def _bind_bodies(self, parent, origin, heading=0.0):
        for body in parent.findall("body"):
            x, y, z = (1000 * float(value) for value in body.get("pos", "0 0 0").split())
            place = origin + [x * cos(heading) - y * sin(heading), x * sin(heading) + y * cos(heading), z]
            turned = heading + float(body.get("euler", "0 0 0").split()[2])
            self.bind_positions[body.attrib["name"]] = place
            self.headings[body.attrib["name"]] = turned
            self._bind_bodies(body, place, turned)

    def place(self, name):
        """A body in the frame of the arm crown."""
        return self.bind_positions[name] - self.bind_positions[CROWN]

    def add(self, region, material, points, faces, bones, tones):
        """Append points with the shares of their bones and with pigment tones from 0, dark, to 1, light."""
        surface = self.surface(region, material)
        start, count = len(surface.vertices), len(points)
        surface.vertices.extend((points + self.bind_positions[CROWN]) / 1000)
        # MuJoCo's 2D gradient is radial. Its dark center to pale edge along a single radius is one ramp of tones.
        tones = np.broadcast_to(np.clip(tones, 0.01, 0.99), count)
        surface.texcoords.extend((0.5, tone) for tone in (0.50 + 0.49 * tones).round(3))
        surface.faces.extend((np.asarray(faces) + start).tolist())
        for bone, shares in bones.items():
            shares = np.broadcast_to(shares, count).round(3)
            if shares.any():
                surface.weights[bone].extend((start + i, shares[i]) for i in np.flatnonzero(shares))

    def assets(self):
        """The skins as elements of the MJCF."""
        assets = ET.fromstring("<assets>" + self.xml(PALETTE) + "</assets>")
        glint = next(material for material in assets.iter("material") if material.attrib["name"] == "skin_glint")
        glint.attrib.update(specular="0", emission=".3")
        for bone in assets.iter("bone"):
            half = self.headings[bone.attrib["body"]] / 2
            bone.set("bindquat", format_vector([cos(half), 0, 0, sin(half)]))
        return assets


class Stem:
    """A smooth line along a row of control points, which touches each stretch between two of them at its middle.

    A place on it is counted in stretches from the first control point. Before the first and beyond the last one it goes
    on straight. The columns after x, y and z of a control point are carried along.
    """

    def __init__(self, controls):
        controls = np.asarray(controls, dtype=float)
        first, last = 2 * controls[0] - controls[1], 2 * controls[-1] - controls[-2]
        self.controls = np.vstack([first, controls, last])

    def at(self, place):
        """The line and its slope per stretch."""
        middle = np.clip(np.round(place), 0, len(self.controls) - 3).astype(int)
        t = (place - middle)[..., None]
        before, own, after = (self.controls[middle + i] for i in range(3))
        line = (0.5 - t) ** 2 / 2 * before + (0.75 - t**2) * own + (0.5 + t) ** 2 / 2 * after
        return line, (t - 0.5) * before - 2 * t * own + (t + 0.5) * after

    def frame(self, place, turn=0.0):
        """The line, the way ahead, and the axes to its left and up, turned together about the way ahead."""
        line, ahead = self.at(place)
        forward = unit(ahead[..., :3])
        left = unit(np.cross([0, 0, 1], forward))
        up = np.cross(forward, left)
        c, s = np.cos(turn)[..., None], np.sin(turn)[..., None]
        return line, forward, c * left + s * up, c * up - s * left

    def nearest(self, points, start, end):
        """The place of the line next to each point, between two places."""
        place = np.full(len(points), (start + end) / 2)
        for _ in range(6):
            line, ahead = self.at(place)
            away, ahead = points - line[:, :3], ahead[:, :3]
            place = np.clip(place + (away * ahead).sum(axis=1) / (ahead**2).sum(axis=1), start, end)
        return place


class Arm(Stem):
    """The skin of one resting arm.

    Its line starts at the mouth and follows the links. Distances count from the first joint, so that the mouth has a
    negative one.
    """

    def __init__(self, number, joints):
        self.number = number
        self.links = len(joints) - 1
        self.link = ARM_LENGTH_MM / self.links
        to_mouth = np.subtract(MOUTH, joints[0])
        self.mouth = -float(np.linalg.norm(to_mouth))
        super().__init__(np.vstack([joints[0] + self.link * unit(to_mouth), joints]))
        # The curled arms also twist a little, so that their suckers show from several sides. The arm that the tendons
        # pull stays flat.
        self.twist = 0 if number == 0 else 0.64 * (-1) ** number

    def section(self, distance):
        """Middle of the arm and the axes forward, to its left and toward its back."""
        turn = self.twist * np.sin(pi * np.clip(distance / ARM_LENGTH_MM, 0, 1))
        return self.frame(distance / self.link + 1, turn)

    def beside(self, points, end):
        """The next distance along the arm to each point, up to an end, and where the point lies there: how far from the
        middle line, in the measure of the radius, and its coordinates across and up."""
        place = self.nearest(points, 1 + self.mouth / self.link, 1 + end / self.link)
        distance = (place - 1) * self.link
        line, forward, left, up = self.section(distance)
        away = points - line
        across, above, beyond = ((away * axis).sum(axis=1) for axis in (left, up, forward))
        height = above / np.where(above < 0, ARM_BELOW, ARM_ABOVE)
        return distance, np.sqrt(across**2 + height**2 + beyond**2), across, above

    def bones(self, distance):
        """Shares of the crown and of the links. They change smoothly from one link to the next."""
        count = len(distance)
        place = distance / self.link - 0.5
        middle = np.round(place)
        t = place - middle
        shares = np.zeros((count, self.links + 1))
        for i, share in ((-1, (0.5 - t) ** 2 / 2), (0, 0.75 - t**2), (1, (0.5 + t) ** 2 / 2)):
            np.add.at(shares, (np.arange(count), np.clip(middle + i + 1, 0, self.links).astype(int)), share)
        return dict(zip((CROWN, *(f"arm{self.number}_{i}" for i in range(self.links))), shares.T))

    def tone(self, distance, across, up):
        """Pigment of the arm: a dark back and a pale side for the suckers, under broad patches."""
        height = up / np.where(up < 0, ARM_BELOW, ARM_ABOVE)
        rise = height / np.maximum(np.hypot(across, height), 1e-9)
        return 0.49 - 0.20 * rise + 0.70 * mottling(distance, 2.2 * across, 2.2 * up, self.number * 0.41)


class Body:
    """Mantle, head, lids, the root of the funnel and the bases of the arms as one solid with one closed skin.

    Called with points, it gives about their distance from the skin, negative inside and positive outside.
    """

    def __init__(self, arms):
        from scipy.interpolate import PchipInterpolator

        self.arms, self.funnel = arms, Stem(FUNNEL)
        x, half, low, high = np.array(BODY_SECTIONS, dtype=float).T
        # The square of the half width runs almost straight into the round ends. The tiny first and last sections give
        # no useful ratio of width to height.
        self.square = PchipInterpolator(x, half**2)
        self.shape = PchipInterpolator(x[1:-1], np.array([(2 * half / (high - low)) ** 2, (low + high) / 2]).T[1:-1])
        points, quads = polygonize(self, *BODY_BOX, GRID_MM)
        self.points = settle(self, points, quads)
        self.faces = triangles(self.points, quads)
        # Irregular pigment spots, spread evenly over mantle and head: middle, size and tone.
        rng = np.random.default_rng(187)
        count = 1100
        clear = self.points[self.parts(self.points)[3][1].min(axis=0) > 3]
        size = np.array([rng.uniform(1.0, 2.4, count), *(rng.uniform(0.9, 1.8, count),) * 2]).T
        tone = rng.choice([-0.21, -0.15, 0.12, 0.19], count)
        self.spots = tuple(zip(clear[rng.integers(len(clear), size=count)], size, tone))
        # How far the lids stand off the smooth skin, and how much darker they are.
        self.relief, self.shade = np.zeros_like(self.points), np.zeros(len(self.points))
        for side in (1, -1):
            self.add_lids(side)

    def trunk(self, points):
        """Distance from mantle and head."""
        x, y, z = points.T
        inside = np.clip(x, *self.square.x[[0, -1]])
        square, steepness = self.square(inside), self.square(inside, 1)
        shaped = np.clip(x, *self.shape.x[[0, -1]])
        (ratio, middle), (widening, bend) = self.shape(shaped).T, self.shape(shaped, 1).T * (shaped == x)
        up = z - middle
        field = square + (x - inside) * steepness - y**2 - ratio * up**2
        gradient = [steepness - widening * up**2 + 2 * ratio * up * bend, -2 * y, -2 * ratio * up]
        return -field / np.maximum(np.linalg.norm(gradient, axis=0), 1.0)

    def around_arms(self, points):
        """For every arm: distance along it, distance from its skin, and the coordinates across it and up."""
        rows = []
        for arm in self.arms:
            distance, away, across, above = arm.beside(points, STUB_MM + STUB_CAP_MM)
            # Beyond the seam the stub dips under the skin of the arm and closes there.
            radius = arm_radius_mm(distance) - DIP_MM * smooth(0, 1.7, distance - SEAM_MM)
            radius = radius * np.sqrt(1 - np.clip((distance - STUB_MM) / STUB_CAP_MM, 0, 1) ** 2)
            rows.append((distance, away - radius, across, above))
        return np.array(rows).transpose(1, 0, 2)

    def around_funnel(self, points):
        """Distance from the skin of the funnel's root, and the place along it."""
        place = self.funnel.nearest(points, 0, FUNNEL_STUB + FUNNEL_CAP)
        line, forward, left, up = self.funnel.frame(place)
        away = points - line[:, :3]
        size = line[:, 3:].T - DIP_MM * smooth(0, 0.3, place - FUNNEL_SEAM)
        size = size * np.sqrt(1 - np.clip((place - FUNNEL_STUB) / FUNNEL_CAP, 0, 1) ** 2 + 1e-4)
        across, above = (away * left).sum(axis=1) / size[0], (away * up).sum(axis=1) / size[1]
        beyond, radius = (away * forward).sum(axis=1), size.min(axis=0)
        return np.sqrt((across**2 + above**2) * radius**2 + beyond**2) - radius, place

    def parts(self, points):
        """Distance from the joined arms, distance from everything else, width of the fillet between the two, what
        around_arms gives, and the share of every arm in the joined ones."""
        # Farther away than this no arm matters.
        aside = np.hypot(points[:, 0] - MOUTH[0], points[:, 1] - MOUTH[1])
        near = np.flatnonzero((aside < 42) & (abs(points[:, 2]) < 22))
        arms = np.zeros((4, len(self.arms), len(points)))
        arms[:2] = 60.0
        arms[..., near] = self.around_arms(points[near])
        along, skin = arms[:2]
        shares = np.exp(-(skin - skin.min(axis=0)) / ARM_FILLET_MM)
        total = shares.sum(axis=0)
        shares /= total
        nearest = skin.min(axis=0) - ARM_FILLET_MM * np.log(total)

        rest = self.trunk(points)
        x, y, z = (points - MOUTH - [0, 0, CROWN_DISC[0]]).T
        disc = np.sqrt((x / CROWN_DISC[1]) ** 2 + (y / CROWN_DISC[2]) ** 2 + (z / CROWN_DISC[3]) ** 2)
        rest = join(rest, (disc - 1) * CROWN_DISC[3], DISC_FILLET_MM)
        eye = np.linalg.norm(points * [1, 0, 1] + abs(points) * [0, 1, 0] - EYE, axis=1) - EYE_DOME_MM
        rest = join(rest, eye, EYE_FILLET_MM)
        beside = np.flatnonzero(np.linalg.norm(points - FUNNEL[2][:3], axis=1) < 30)
        tube, place = self.around_funnel(points[beside])
        rest[beside] = join(rest[beside], tube, 0.4 + 5.0 * (1 - smooth(0.8, FUNNEL_SEAM - 0.2, place)))

        # The fillet to the head fades out along the arm and is narrow on the underside.
        width = HEAD_FILLET_MM * (1 - smooth(0, 8, (shares * along).sum(axis=0)))
        width = 0.4 + width * (0.15 + 0.85 * smooth(-3, 2, points[:, 2]))
        return nearest, rest, width, arms, shares

    def solid(self, points):
        """Distance from the body before the mouth is cut into it."""
        nearest, rest, width, *_ = self.parts(points)
        # Round the mouth the bases of the arms form one flat floor. Farther out it lies below everything else.
        aside = np.hypot(points[:, 0] - MOUTH[0], points[:, 1] - MOUTH[1])
        floor = FLOOR_MM - 8 * smooth(5, 30, aside) - points[:, 2]
        return -join(-join(nearest, rest, width), -floor, 2.0)

    def __call__(self, points):
        mouth = np.linalg.norm(points - MOUTH - [0, 0, FLOOR_MM], axis=1) - 2.2
        return -join(-self.solid(points), mouth, 0.5)

    def add_lids(self, side):
        """Cut a hole into the skin round one eye and sew the lids into it. The right eye mirrors the left one."""
        mirror = np.array([1, side, 1])
        away = self.points * mirror - EYE
        x, y, ahead = EYE_AXES @ away.T
        aside = np.maximum(np.hypot(x, y), 1e-9)
        beyond = EYE_DOME_MM * (np.arctan2(aside, ahead) - lid_angle(x / aside, y / aside))
        # The root of the funnel lies in the cone of sight, too, and stays.
        near = (np.linalg.norm(away, axis=1) < 15) & (self.around_funnel(self.points)[0] > 1)
        inside = near & (beyond < LIDS[0][0] + 0.7)
        left, faces, border = cut(self.faces, inside)

        beyond, height, shade = np.repeat(LIDS, LID_POINTS, axis=0).T
        x, y = np.tile(unit(eye_ring(LID_POINTS) * EYE_OPENING), (len(LIDS), 1)).T
        angle = lid_angle(x, y) + beyond / EYE_DOME_MM
        ray = np.stack([np.sin(angle) * x, np.sin(angle) * y, np.cos(angle)], axis=1) @ EYE_AXES * mirror
        points = onto(self, EYE * mirror + 9.0 * ray, ray)
        # The inner edge runs straight down to the eyeball. A hidden point behind it keeps the skin closed.
        out = np.where(beyond[:, None] > 0, unit(slope(self, points)[1]), EYE_AXES[2] * mirror)
        relief = height[:, None] * out
        points = np.vstack([points, points[-LID_POINTS:].mean(axis=0)])
        relief, shade = np.vstack([relief, relief[-LID_POINTS:].mean(axis=0)]), np.r_[shade, shade[-1]]

        start = len(left)
        self.points = np.vstack([self.points[left], points])
        self.relief = np.vstack([self.relief[left], relief])
        self.shade = np.r_[self.shade[left], shade]
        strip = sew(self.points, border, np.arange(start, start + LID_POINTS)[::side])
        lids = start + rings(len(LIDS), LID_POINTS, end=True)[:, ::side]
        self.faces = np.concatenate([faces, strip, lids])

    def bones(self, points):
        """Shares of the bones in every point: the links along an arm, the crown everywhere else."""
        nearest, rest, width, (along, *_), shares = self.parts(points)
        shares = shares * np.clip(0.5 + (rest - nearest) / (2 * width), 0, 1)
        bones = {}
        for arm, distance, share in zip(self.arms, along, shares):
            links = arm.bones(distance)
            bones |= {link: links[link] * share for link in (f"arm{arm.number}_0", f"arm{arm.number}_1")}
        return {CROWN: 1 - sum(bones.values()), **bones}

    def crease(self, points):
        """How deep points lie in the crease between an arm and the belly or the head beside it, from 0 to 1."""
        rows = []
        for arm in self.arms:
            distance, away, *_ = arm.beside(points, CREASE_END_MM)
            rows.append((distance, away - arm_radius_mm(distance)))
        along, skin = np.array(rows).transpose(1, 0, 2)
        nearest = skin.argmin(axis=0), np.arange(len(points))
        apart = np.maximum(skin[nearest], self.parts(points)[1])
        return (1 - smooth(*CREASE_MM, apart)) * smooth(2, 8, along[nearest])

    def tones(self, points, normals):
        """Pigment of the body, with small spots on mantle and head, and that of the arms."""
        nearest, rest, width, (along, _, across, up), shares = self.parts(points)
        spots = np.zeros(len(points))
        for middle, size, tone in self.spots:
            near = np.flatnonzero(abs(points[:, 0] - middle[0]) < 2 * size[0])
            spots[near] += tone * np.exp(-1.4 * (((points[near] - middle) / size) ** 2).sum(axis=1))
        # The funnel stays plain.
        tube, place = self.around_funnel(points)
        beside = 1 - (1 - smooth(0.5, 3, tube)) * smooth(0.5, 1.5, place)
        tones = pigment(points, normals[:, 2], spots * beside)
        shares = shares * np.clip(0.5 + (rest - nearest) / (2 * width), 0, 1) * smooth(-6, 6, along)
        arms = np.array([arm.tone(*rows) for arm, *rows in zip(self.arms, along, across, up)])
        tones = tones * (1 - shares.sum(axis=0)) + (arms * shares).sum(axis=0)
        return tones + (CREASE_TONE - tones) * self.crease(points) * beside

    def draw(self, builder):
        """Add the skin with its lids, bones and pigment."""
        tones = self.tones(self.points, unit(slope(self, self.points)[1])) - self.shade
        points, bones = self.points + self.relief, self.bones(self.points)
        builder.add("mantle_head_and_crown", "mantle", points, self.faces, bones, tones)


def add_arm(builder, body, arm):
    """The free part of an arm, from inside the body's skin to the tip."""
    tip = ARM_LENGTH_MM
    distance = np.r_[SEAM_MM - 2.0, np.linspace(SEAM_MM - 1.0, tip - 0.6, 98), tip - 0.25, tip - 0.06]
    # Up to the seam the skin lies under that of the body. The tip is round.
    radius = arm_radius_mm(distance) - DIP_MM * (1 - smooth(-0.7, 1.0, distance - SEAM_MM))
    radius[0] -= 0.6
    radius[-2:] *= 0.8, 0.45
    spokes = 18
    c, s = circle(spokes)
    line, _, left, up = arm.section(distance)
    across, above = radius[:, None] * c, radius[:, None] * s * np.where(s < 0, ARM_BELOW, ARM_ABOVE)
    points = (line[:, None] + across[..., None] * left[:, None] + above[..., None] * up[:, None]).reshape(-1, 3)
    points = np.vstack([points, arm.section(np.array([distance[0] - 0.3, tip]))[0]])
    along = np.r_[np.repeat(distance, spokes), distance[0], tip]
    tones = arm.tone(along, np.r_[across.ravel(), 0, 0], np.r_[above.ravel(), 0, 0])
    tones += (CREASE_TONE - tones) * body.crease(points)
    faces = rings(len(distance), spokes, start=True, end=True)
    builder.add(f"arm{arm.number}", "mantle", points, faces, arm.bones(along), tones)


def sucker_row(second):
    """Distances of the suckers of one row from the mouth and their diameters, on the arm of the table."""
    places, sizes = np.array(SUCKERS, dtype=float).T
    row = [SUCKER_ROWS_START]
    while len(row) < SUCKERS_PER_ROW:
        # The spacing goes with the mean diameter of two neighbors.
        size = np.interp(row[-1], places, sizes)
        size = (size + np.interp(row[-1] + SUCKER_SPACING * size, places, sizes)) / 2
        row.append(row[-1] + SUCKER_SPACING * size)
    row = np.array(row)
    if second:
        row = row[:-1] + SUCKER_SHIFT * np.diff(row)
    row = np.r_[FIRST_SUCKERS[second], row][:SUCKERS_PER_ROW]
    return row, np.interp(row, places, sizes)


def add_suckers(builder, body, arm):
    """Two rows of cups on stalks along the lower side of an arm."""
    rows = [sucker_row(second) for second in (0, 1)]
    distance = np.concatenate([row for row, _ in rows]) * (ARM_LENGTH_MM - arm.mouth) / SUCKER_ARM_MM + arm.mouth
    size = np.concatenate([sizes for _, sizes in rows])
    # The first row lies toward the front pair of arms, so that left and right arms mirror each other. The first sucker
    # of each row stands on the middle line.
    first = -1 if arm.number < 4 else 1
    side = np.repeat([first, -first], SUCKERS_PER_ROW)
    side[[0, SUCKERS_PER_ROW]] = 0
    line, forward, left, up = arm.section(distance)
    axis = (
        np.where(side, side * sin(SUCKER_LEAN), 0)[:, None] * left - np.where(side, cos(SUCKER_LEAN), 1)[:, None] * up
    )
    radius, aside = arm_radius_mm(distance), side * SUCKER_ASIDE * size
    foot = line + aside[:, None] * left - (ARM_BELOW * np.sqrt(radius**2 - aside**2))[:, None] * up
    # Near the mouth the suckers stand on the skin of the body.
    near = distance < SEAM_MM
    foot[near] = onto(body.solid, foot[near], axis[near])
    level = np.array([next(i for i, shape in enumerate(SUCKER_SHAPES) if d >= shape[0]) for d in size])
    for on_body, (i, (_, spokes, shape)) in product((True, False), enumerate(SUCKER_SHAPES)):
        chosen = np.flatnonzero((near == on_body) & (level == i))
        if not len(chosen):
            continue
        reach, depth, tone = np.array(shape).T
        c, s = circle(spokes)
        out, ahead = axis[chosen][:, None], forward[chosen][:, None]
        around = c[:, None] * ahead + s[:, None] * np.cross(out, ahead)
        scale = size[chosen][:, None, None]
        rim = foot[chosen][:, None] + SUCKER_HEIGHT * scale * out
        circles = [rim + scale * (r * around - z * out) for r, z in zip(reach[:-1], depth[:-1])]
        # Slide the foot of the stalk along it to the skin on which it stands, and a little deeper.
        if on_body:
            ways = np.repeat(out[:, 0], spokes, axis=0)
            circles[0] = onto(body.solid, circles[0].reshape(-1, 3), ways).reshape(circles[0].shape)
            bones = body.bones(foot[chosen])
        else:
            # The section of the arm is an ellipse. In shares of its axes it is a circle.
            section = np.stack([left[chosen], up[chosen]], axis=2)
            shares = 1 / np.stack([radius[chosen], ARM_BELOW * radius[chosen]], axis=1)[:, None]
            start, way = (circles[0] - line[chosen][:, None]) @ section * shares, out @ section * shares
            half, square = (start * way).sum(axis=2), (way**2).sum(axis=2)
            root = np.sqrt(np.maximum(half**2 - square * ((start**2).sum(axis=2) - 1), 0))
            circles[0] = circles[0] + ((root - half) / square)[..., None] * out
            bones = arm.bones(distance[chosen])
        circles[0] = circles[0] - 0.05 * scale * out
        points = np.concatenate([*circles, rim - depth[-1] * scale * out], axis=1)
        count = points.shape[1]
        faces = rings(len(circles), spokes, end=True) + count * np.arange(len(chosen))[:, None, None]
        # All points of a sucker follow the same bones, so that it keeps its shape.
        bones = {bone: np.repeat(share, count) for bone, share in bones.items()}
        tones = np.tile(np.r_[np.repeat(tone[:-1], spokes), tone[-1]], len(chosen))
        builder.add(f"arm{arm.number}_suckers", "cup", points.reshape(-1, 3), faces.reshape(-1, 3), bones, tones)


def add_eyes(builder):
    """Irises, pupils and highlights on the eyeballs, drawn on the left eye and mirrored for the right one."""
    wide, high = EYE_OPENING[0] / 2, EYE_OPENING[1] / 2
    spokes = 40
    c, s = eye_ring(spokes).T

    def dome(x, y, radius):
        return EYE + np.stack([x, y, np.sqrt(radius**2 - x**2 - y**2)], axis=1) @ EYE_AXES

    # The iris lies on the ball and reaches under the lids. Fine streaks run in from its dark edge.
    streaks = np.random.default_rng(23).normal(size=(2, spokes))
    shares = np.array([1.12, 1.0, 0.88, 0.73, 0.55, 0.36, 0.18])
    light = np.array([0.08, 0.20, 0.55, 0.80, 0.72, 0.52, 0.40])
    iris = [dome(share * wide * c, share * high * s, EYE_BALL_MM / 2) for share in shares]
    iris = np.vstack([*iris, dome(np.zeros(1), np.zeros(1), EYE_BALL_MM / 2)])
    gold = light[:, None] + 0.06 * s + 0.05 * np.outer(np.sin(3.0 * shares), streaks[0]) + 0.02 * streaks[1]

    # The pupil is a level bar that widens toward its rounded ends. Its lower edge is the straighter one.
    length, thin, thick = np.array(PUPIL) / 2
    columns = 25
    x = length * np.sin(np.linspace(-pi / 2, pi / 2, columns))
    share = np.minimum(abs(x) / (length - 0.7), 1) ** 3
    half = (thin + (thick - thin) * share) * np.sqrt(1 - np.maximum(abs(x) - length + 0.7, 0) ** 2 / 0.7**2)
    parts = (-1, -0.6, 0, 0.6, 1)
    pupil = np.vstack([dome(x, i * half + 0.3 * share, EYE_BALL_MM / 2 + 0.13 - 0.07 * abs(i)) for i in parts])
    row, column = (i.ravel() for i in np.meshgrid(np.arange(4), np.arange(columns - 1), indexing="ij"))
    a = row * columns + column
    bar = np.stack([a, a + columns + 1, a + 1, a, a + columns, a + columns + 1], axis=1).reshape(-1, 3)

    # The highlight fades at its edge into the color of the iris.
    x, y, radius = HIGHLIGHT
    ring = radius * eye_ring(12)
    x, y = (np.vstack([ring, 0.5 * ring, [(0, 0)]]) + [x, y]).T
    highlight, bright = dome(x, y, EYE_BALL_MM / 2 + 0.18), np.r_[np.zeros(12), np.ones(13)]

    for side in (1, -1):
        mirror = np.array([1, side, 1])
        faces = rings(2, 12, end=True)[:, ::side]
        builder.add("eye_highlights", "glint", highlight * mirror, faces, {CROWN: 1}, bright)
        faces = rings(len(shares), spokes, end=True)[:, ::side]
        builder.add("irises", "iris", iris * mirror, faces, {CROWN: 1}, np.r_[gold.ravel(), 0.4])
        builder.add("horizontal_pupils", "eye", pupil * mirror, bar[:, ::side], {CROWN: 1}, 0.12)


def add_funnel(builder, body):
    """The free part of the funnel: a tapering tube with a soft lip. Its bore runs back into the dark."""
    spokes = 28
    c, s = circle(spokes)
    tip = len(FUNNEL) - 1
    outside = np.r_[FUNNEL_SEAM - 0.5, np.linspace(FUNNEL_SEAM - 0.3, tip - 0.1, 14)]
    dip = DIP_MM * (1 - smooth(-0.15, 0.2, outside - FUNNEL_SEAM)) + 0.8 * (outside < FUNNEL_SEAM - 0.4)
    # Round the lip and down the bore: place from the tip, depth under the outer skin in walls, and tone. The bore ends
    # before it comes close to the skin of the head, which moves a little when the arm beside it bends.
    lip = ((-0.03, 0.11, 0.60), (0.02, 0.39, 0.68), (0.02, 0.69, 0.66), (-0.05, 0.96, 0.50), (-0.2, 1.06, 0.30))
    lip = np.array(lip + ((-0.5, 1.17, 0.12), (-0.88, 2.2, 0.05)))
    place = np.r_[outside, tip + lip[:, 0]]
    line, forward, left, up = body.funnel.frame(place)
    width, height = (line[:, 3:] - np.r_[dip, FUNNEL_WALL_MM * lip[:, 1]][:, None]).T
    points = line[:, None, :3] + (width[:, None] * c)[..., None] * left[:, None]
    points = points + (height[:, None] * s)[..., None] * up[:, None]
    normals = (c / width[:, None])[..., None] * left[:, None] + (s / height[:, None])[..., None] * up[:, None]
    skin, normals = (rows[: len(outside)].reshape(-1, 3) for rows in (points, unit(normals)))
    tones = np.r_[pigment(skin, normals[:, 2]), np.repeat(lip[:, 2], spokes), 0.5, 0.05]
    ends = body.funnel.at(np.array([place[0] - 0.02, place[-1] - 0.1]))[0][:, :3]
    faces = rings(len(place), spokes, start=True, end=True)
    builder.add("funnel", "mantle", np.vstack([points.reshape(-1, 3), ends]), faces, {CROWN: 1}, tones)


def add_lips(builder, body):
    """Soft pleated lips round the dark mouth."""
    spokes = 32
    c, s = circle(spokes)
    down = np.array([0, 0, -1.0])
    # Distance from the middle, height over the skin and tone.
    lips = ((3.4, -0.05, 0.56), (2.9, 0.12, 0.60), (2.4, 0.42, 0.70), (1.9, 0.50, 0.78), (1.45, 0.25, 0.60))
    lips = np.array(lips + ((1.15, -0.5, 0.26), (0.9, -1.4, 0.06)))
    radius, relief, tone = np.repeat(lips, spokes, axis=0).T
    pleats = 1 + 0.05 * np.cos(8 * 2 * pi * np.arange(spokes) / spokes)
    x, y = lips[:, :1] * pleats * c, -lips[:, :1] * pleats * s
    place = np.array(MOUTH) + np.stack([x.ravel(), y.ravel(), np.full(len(radius), FLOOR_MM)], axis=1)
    points = onto(body.solid, place, down) + relief[:, None] * down
    points = np.vstack([points, points[-spokes:].mean(axis=0) - 0.3 * down])
    builder.add("lips", "cup", points, rings(len(lips), spokes, end=True), {CROWN: 1}, np.r_[tone, 0.03])


def add_integument(root, links):
    """Draw the animal over the bodies of an MJCF and add the skins to it."""
    builder = RestingSkin(ET.tostring(root, encoding="unicode"))
    arms = []
    for number in range(len(ARM_ANGLES)):
        joints = [builder.place(f"arm{number}_{i}") for i in range(links)]
        heading = builder.headings[f"arm{number}_{links - 1}"]
        joints.append(joints[-1] + ARM_LENGTH_MM / links * np.array([cos(heading), sin(heading), 0]))
        arms.append(Arm(number, joints))
    body = Body(arms)
    body.draw(builder)
    add_eyes(builder)
    add_funnel(builder, body)
    add_lips(builder, body)
    for arm in arms:
        add_arm(builder, body, arm)
        add_suckers(builder, body, arm)
    asset = root.find("asset")
    assert asset is not None
    asset.extend(builder.assets())
