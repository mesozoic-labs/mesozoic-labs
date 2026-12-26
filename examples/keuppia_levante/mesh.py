"""Closed meshes from distance fields, and rows of rings, for the drawn skins in surface.py.

A field is a function of points. It gives about the distance of every point from a surface, negative inside the body and
positive outside.
"""

from math import pi

import numpy as np


def slope(field, points, step=1e-3):
    """Value of a field at some points and its gradient there."""
    shifts = np.vstack([np.eye(3), -np.eye(3)]) * step
    values = field((points + shifts[:, None]).reshape(-1, 3)).reshape(6, -1)
    return values.mean(axis=0), ((values[:3] - values[3:]) / (2 * step)).T


def onto(field, points, direction, rounds=6):
    """Slide points along a direction until they lie on the surface."""
    for _ in range(rounds):
        value, gradient = slope(field, points)
        steepness = (gradient * direction).sum(axis=1)
        points = points - np.clip(value / steepness, -2, 2)[:, None] * direction
    return points


def corner_groups():
    """For every pattern of inside corners of a grid cell, the group of each corner, named after its first member.

    Inside corners belong together along the edges of the cell, outside corners also across its faces. One sheet of the
    surface runs between a group of inside corners and a group of outside ones.
    """
    corners = np.array(list(np.ndindex(2, 2, 2)))
    steps = abs(corners[:, None] - corners).sum(axis=2)
    inside = (np.arange(256)[:, None] >> np.arange(8)) % 2 == 1
    joined = (inside[:, :, None] == inside[:, None]) & (steps <= np.where(inside, 1, 2)[:, :, None])
    groups = np.tile(np.arange(8), (256, 1))
    for _ in range(7):
        groups = np.where(joined, groups[:, None], 8).min(axis=2)
    return groups


def polygonize(field, lower, upper, step):
    """Points and quads of the surface inside a box, by surface nets.

    Every cell of a grid gets one point for each sheet of the surface that runs through it. The four cells round an edge
    of the grid that the surface crosses make one quad. So every edge of the mesh belongs to exactly two quads, also
    where two sheets come close to each other. surface_net in the hide_surface.py of the Velociraptor sets one point into
    each cell and cannot keep such sheets apart.
    """
    axes = [low + step * np.arange(np.ceil((high - low) / step) + 1) for low, high in zip(lower, upper)]
    shape = tuple(len(axis) for axis in axes)
    values = field(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)).reshape(shape)
    inside = values < 0
    wall = np.pad(np.zeros(np.subtract(shape, 2), dtype=bool), 1, constant_values=True)
    assert not (inside & wall).any(), "the body does not fit into the box"
    pattern = np.zeros(shape, dtype=int)
    for i, corner in enumerate(np.ndindex(2, 2, 2)):
        pattern += np.roll(inside, np.negative(corner), axis=(0, 1, 2)) * 2**i
    groups = corner_groups()
    sheets, places, quads = [], [], []
    for axis in range(3):
        ahead, u, v = np.roll(np.eye(3, dtype=int), -axis, axis=0)
        start, end = (np.moveaxis(inside, axis, 0)[part] for part in (slice(None, -1), slice(1, None)))
        node = np.argwhere(np.moveaxis(start != end, 0, axis))
        a, b = values[tuple(node.T)], values[tuple((node + ahead).T)]
        crossing = lower + step * (node + (a / (a - b))[:, None] * ahead)
        quad = []
        for corner in (0 * u, u, u + v, v):
            cell = tuple((node - corner).T)
            near, far = (groups[pattern[cell], place @ [4, 2, 1]] for place in (corner, corner + ahead))
            sheet = np.where(a < 0, 8 * near + far, near + 8 * far)
            quad.append(64 * np.ravel_multi_index(cell, shape) + sheet)
        sheets.append(np.concatenate(quad))
        places.append(np.tile(crossing, (4, 1)))
        turned = np.stack(quad, axis=1)
        quads.append(np.where((a < 0)[:, None], turned, turned[:, ::-1]))
    # A point lies in the middle of all crossings of its sheet.
    used, index = np.unique(np.concatenate(sheets), return_inverse=True)
    count = np.bincount(index)
    points = np.stack([np.bincount(index, weights=column) / count for column in np.concatenate(places).T], axis=1)
    return points, np.searchsorted(used, np.concatenate(quads))


def settle(field, points, quads, rounds=6):
    """Lay the points of a mesh on the surface and spread them evenly over it."""
    ends = np.concatenate([quads, np.roll(quads, -1, axis=1)]).T.ravel()
    others = np.concatenate([np.roll(quads, -1, axis=1), quads]).T.ravel()
    count = np.bincount(ends)
    for turn in range(rounds):
        value, gradient = slope(field, points)
        square = (gradient**2).sum(axis=1)
        points = points - np.clip(value / square, -1, 1)[:, None] * gradient
        # The last two rounds only lay them on the surface.
        if turn < rounds - 2:
            middle = np.stack([np.bincount(ends, weights=points[others, i]) / count for i in range(3)], axis=1)
            shift = middle - points
            points = points + 0.6 * (shift - ((shift * gradient).sum(axis=1) / square)[:, None] * gradient)
    return points


def triangles(points, quads):
    """Cut each quad along its shorter diagonal."""
    a, b, c, d = np.moveaxis(points[quads], 1, 0)
    # A tie goes to the first diagonal, whatever the last digit says.
    first = np.linalg.norm(a - c, axis=1) < np.linalg.norm(b - d, axis=1) + 1e-6
    cuts = np.where(first[:, None], quads[:, [0, 1, 2, 0, 2, 3]], quads[:, [1, 2, 3, 1, 3, 0]])
    return cuts.reshape(-1, 3)


def circle(spokes):
    """Cosine and sine of evenly spaced directions."""
    turn = 2 * pi * np.arange(spokes) / spokes
    return np.cos(turn), np.sin(turn)


def rings(count, spokes, *, start=False, end=False):
    """Triangles between rings of points that run counterclockwise round the way ahead.

    A closed end takes one more point. These points stand after all rings, first that of the start.
    """
    row, spoke = (index.ravel() for index in np.meshgrid(np.arange(count - 1), np.arange(spokes), indexing="ij"))
    a, b = row * spokes + spoke, row * spokes + (spoke + 1) % spokes
    faces = [np.stack([a, b, b + spokes], axis=1), np.stack([a, b + spokes, a + spokes], axis=1)]
    j, after = np.arange(spokes), (np.arange(spokes) + 1) % spokes
    point = count * spokes
    if start:
        faces.append(np.stack([after, j, np.full(spokes, point)], axis=1))
        point += 1
    if end:
        last = (count - 1) * spokes
        faces.append(np.stack([last + j, last + after, np.full(spokes, point)], axis=1))
    return np.concatenate(faces)


def cut(faces, marked):
    """Take the faces with a marked point out of a mesh.

    Returns the points that are left, the faces between them, and the border of the hole in the order of the faces that
    filled it. Faces and border count the points that are left.
    """
    gone = marked[faces].any(axis=1)
    edges = np.concatenate([np.roll(faces[gone], -i, axis=1)[:, :2] for i in range(3)]).tolist()
    used = set(map(tuple, edges))
    after = {a: b for a, b in edges if (b, a) not in used}
    border = [min(after)]
    while after[border[-1]] != border[0]:
        border.append(after[border[-1]])
    assert len(border) == len(after), "the marked points leave more than one hole"
    left, faces = np.unique(faces[~gone], return_inverse=True)
    return left, faces.reshape(-1, 3), np.searchsorted(left, border)


def sew(points, border, ring):
    """Triangles between the border of a hole and a ring inside it. Both list their points the same way round."""
    border = np.roll(border, -np.linalg.norm(points[border] - points[ring[0]], axis=1).argmin())
    border, ring = np.r_[border, border[0]], np.r_[ring, ring[0]]
    faces, i, j = [], 0, 0
    while i + 1 < len(border) or j + 1 < len(ring):
        # The next edge goes ahead on the border or on the ring, whichever is shorter. A tie goes to the border.
        ahead = np.linalg.norm(points[border[i + 1]] - points[ring[j]]) if i + 1 < len(border) else np.inf
        inside = np.linalg.norm(points[border[i]] - points[ring[j + 1]]) if j + 1 < len(ring) else np.inf
        if ahead < inside + 1e-6:
            faces.append((border[i], border[i + 1], ring[j]))
            i += 1
        else:
            faces.append((border[i], ring[j + 1], ring[j]))
            j += 1
    return np.array(faces)
