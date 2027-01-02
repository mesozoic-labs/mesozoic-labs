"""Weights of all parts from the volumes of the outlines, and the springs that hold neck and tail.

Each part weighs its volume times the density of its tissue. One common factor then brings the whole animal to the
weight that Brassey et al. 2015 estimate for this skeleton. The model file holds each weight with eight digits, so that
they add up to it within 0.1 g. The upper arm and the thigh reach up into the trunk: this muscle swings with the bone,
so it counts with the leg and is taken off the trunk. The parts of Dempsey et al. 2025 are cut elsewhere and weigh
something else: their tail begins at the hips, their neck has no shoulders, and their thigh has all the muscle up to the
hip blade.

Volumes are integrals of the products of (x, y, z, 1) with each other. These 4 by 4 matrices add up like the shapes they
belong to, so a leg is taken off the trunk by a plain difference.
"""

from itertools import pairwise
from math import ceil, sqrt
from typing import NamedTuple

import numpy as np

from .axial import (
    CLOSED,
    HEAD,
    NECK_JOINT,
    PLATES,
    SNOUT,
    SPIKES,
    TAIL_JOINTS,
    TAIL_TIP,
    half_width,
    plate_surface,
    section,
    spike_surface,
)
from .limbs import FORE_RINGS, HIND_RINGS, flesh_sides, morphology, segments

# Weight of this individual in kg after Brassey, Maidment and Barrett 2015 (doi.org/10.1098/rsbl.2014.0984).
WEIGHT = 1560.0
# Densities in kg/m3 that Dempsey et al. 2025 used for the same skeleton (doi.org/10.1111/brv.70026): the lungs make the
# trunk lighter, and ARMOR stands for plates and spikes.
TRUNK, NECK, OTHER_FLESH, ARMOR = 850, 800, 1000, 2000
# Greatest edge of the cells of the volume integrals.
CELL = 0.005
MIRROR = np.diag((1.0, -1.0, 1.0, 1.0))

GRAVITY = 9.81
# The weight beyond a sprung joint bends it down by this angle (2.3 degrees). Sideways a joint has a quarter of the
# stiffness. DAMPING_SHARE is the damping of each joint as a share of its critical damping. All three are chosen: neck
# and tail give way a little in the walk and come to rest again.
SAG = 0.04
SIDEWAYS = 0.25
DAMPING_SHARE = {
    "neck_pitch": 0.37,
    "neck_yaw": 0.30,
    "tail_1_yaw": 0.18,
    "tail_1_pitch": 0.13,
    "tail_2_yaw": 0.18,
    "tail_3_yaw": 0.27,
    "tail_3_pitch": 0.20,
    "tail_4_yaw": 0.42,
}


class Part(NamedTuple):
    """The body that carries the part, its mass, its center in the neutral pose, and the covariance of its mass."""

    body: str
    mass: float
    center: np.ndarray
    spread: np.ndarray


def _cells(low, high):
    """Middles of even steps from low to high."""
    count = ceil((high - low) / CELL)
    return low + (np.arange(count) + 0.5) * (high - low) / count


def _between(low, high, x, z):
    """Integral over the space between the surfaces y = low and y = high, given for all cells of x (rows) and z."""
    plane = np.stack(np.broadcast_arrays(x[:, None], z, 1.0))
    result = np.empty((4, 4))
    result[np.ix_((0, 2, 3), (0, 2, 3))] = np.einsum("aij,bij,ij->ab", plane, plane, high - low)
    result[1, (0, 2, 3)] = result[(0, 2, 3), 1] = np.einsum("aij,ij->a", plane, (high**2 - low**2) / 2)
    result[1, 1] = ((high**3 - low**3) / 3).sum()
    return result * (x[1] - x[0]) * (z[1] - z[0])


def _enclosed(vertices, faces):
    """Integral over the inside of a closed surface: the sum of the wedges from the origin to its triangles."""
    corners = vertices[np.asarray(faces)]
    volume = np.linalg.det(corners) / 6
    tips = np.concatenate((corners, corners.sum(axis=1, keepdims=True)), axis=1)
    result = np.empty((4, 4))
    result[:3, :3] = np.einsum("i,ija,ijb->ab", volume, tips, tips) / 20
    result[3, :3] = result[:3, 3] = np.einsum("i,ia->a", volume, tips[:, 3]) / 4
    result[3, 3] = volume.sum()
    return result


def _stretch(start, end):
    """Tail, trunk, neck or closed head between two cuts, without the parts of the legs inside it."""
    x, z = _cells(start, end), _cells(CLOSED[:, 1].min(), CLOSED[:, 2].max())
    side = np.array([half_width(section(CLOSED, cut), z) for cut in x])
    result = _between(-side, side, x, z)
    for leg in ("lf", "lh"):
        inner, outer = flesh_sides(leg, x, z)
        inner, outer = np.maximum(inner, -side), np.minimum(outer, side)
        inside = _between(inner, np.maximum(inner, outer), x, z)
        result -= inside + MIRROR @ inside @ MIRROR
    return result


def _leg(leg):
    """Upper segment, lower segment and foot of a left leg, cut level at elbow or knee and at wrist or ankle."""
    joint = np.array(morphology(leg)[0])
    middle = joint + segments(leg)[0]
    top = (FORE_RINGS if leg.endswith("f") else HIND_RINGS)[0][0]
    x = _cells(joint[0] - 0.5, joint[0] + 0.5)
    levels = (top, middle[2], morphology(leg)[2], 0.0)
    return [_between(*flesh_sides(leg, x, z), x, z) for z in (_cells(low, high) for high, low in pairwise(levels))]


def body_parts():
    """All parts by the name of the geom, or of the leg body, that carries their weight."""
    trunk = np.linspace(TAIL_JOINTS[0][0], NECK_JOINT[0], 4)
    tail = [TAIL_TIP[0], *(x for x, _, _ in TAIL_JOINTS[::-1])]
    found = {
        name: ("torso", TRUNK * _stretch(*ends))
        for name, ends in zip(("pelvis", "ribs", "chest"), pairwise(trunk), strict=True)
    }
    found["neck"] = "neck", NECK * _stretch(NECK_JOINT[0], HEAD)
    found["skull"] = "neck", OTHER_FLESH * _stretch(HEAD, SNOUT[0])
    for i, ends in zip((4, 3, 2, 1), pairwise(tail), strict=True):
        found[f"tail_{i}"] = f"tail_{i}", OTHER_FLESH * _stretch(*ends)
    for end in "fh":
        for segment, integral in zip(("upper", "lower", "foot"), _leg("l" + end), strict=True):
            for side, turn in (("l", np.eye(4)), ("r", MIRROR)):
                name = f"{side}{end}_{segment}"
                found[name] = name, OTHER_FLESH * turn @ integral @ turn

    def armor(vertices, faces, liters):
        integral = _enclosed(vertices, faces)
        return ARMOR * liters / 1000 / integral[3, 3] * integral

    trunk_plates = np.zeros((4, 4))
    for i, (body, *_, liters) in enumerate(PLATES, 1):
        vertices, faces, _ = plate_surface(i)
        if body == "torso":
            trunk_plates += armor(vertices, faces, liters)
        else:
            found[f"plate_{i:02d}"] = body, armor(vertices, faces, liters)
    found["trunk_armour_inertia"] = "torso", trunk_plates
    for pair, (*_, liters) in enumerate(SPIKES, 1):
        for side, tag in ((-1, "r"), (1, "l")):
            found[f"caudal_spike_{pair}_{tag}"] = "tail_4", armor(*spike_surface(pair, side), liters)

    factor = WEIGHT / sum(integral[3, 3] for _, integral in found.values())
    parts = {}
    for name, (body, integral) in found.items():
        center = integral[:3, 3] / integral[3, 3]
        spread = integral[:3, :3] / integral[3, 3] - np.outer(center, center)
        parts[name] = Part(body, factor * integral[3, 3], center, spread)
    return parts


def springs(parts):
    """Stiffness (N m/rad) and damping (N m s/rad) of the joints of neck and tail."""
    result = {}
    for joint, share in DAMPING_SHARE.items():
        link, turn = joint.rsplit("_", 1)
        if link == "neck":
            pivot, carried = NECK_JOINT, ["neck"]
        else:
            first = int(link[-1])
            pivot, carried = TAIL_JOINTS[first - 1], [f"tail_{i}" for i in range(first, 5)]
        beyond = [(part, part.center - pivot) for part in parts.values() if part.body in carried]
        torque = GRAVITY * abs(sum(part.mass * arm[0] for part, arm in beyond))
        # Pitch turns about y, yaw about z.
        plane = (0, 2) if turn == "pitch" else (0, 1)
        inertia = sum(part.mass * sum(part.spread[i, i] + arm[i] ** 2 for i in plane) for part, arm in beyond)
        stiffness = torque / SAG * (1 if turn == "pitch" else SIDEWAYS)
        result[joint] = float(f"{stiffness:.3g}"), float(f"{2 * share * sqrt(stiffness * inertia):.3g}")
    return result
