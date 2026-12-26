"""The Stegosaurus example keeps the proportions of the skeleton that it shows, NHMUK PV R36730.

Meters, kilograms and degrees. x points forward from the hip joints, y to the left and z up from the ground. Each
proportion has its best value and the lowest and highest one that the evidence allows. The distances between two joints
of a leg and the size of plates and spikes are measured on the bones. The standing pose, the flesh and the places that
depend on them are estimates. How high the head and the tail are held, how deep the belly hangs, and on which side and how
far outward each plate leans is chosen. Plates and spikes are drawn without their horn.

Sources:

- Bones, surface scan of the mounted skeleton, and all places taken from it: Maidment, Brassey and Barrett 2015,
  doi:10.1371/journal.pone.0138352. The left foreleg, the left hip blade and tail vertebrae 4 to 19 of the mount are
  replicas. Each cut through trunk, neck, tail and legs is drawn round these bones, and so are the soles. The outlines of
  plates and spikes come from the photographs of the same paper.
- Plate 14, which was never found: that of the skeleton USNM 4934 in Gilmore 1914, doi:10.5479/si.03629236.89.i.
- Flesh of the tail: Mallison 2011, Palaeontologia Electronica 14 (2) 10A, for the relative Kentrosaurus.
- Head: Lautenschlager et al. 2016, doi:10.1038/srep26495.
- Stops of elbow and knee: Kentrosaurus in Mallison 2010, doi:10.1007/s00015-010-0024-2. The knee stops at 175
  instead of 180 degrees so that it does not lock.
- Weight: Brassey, Maidment and Barrett 2015, doi:10.1098/rsbl.2014.0984.
- Densities, center of mass and load on the hind feet: Dempsey et al. 2025, doi:10.1111/brv.70026.
"""

from itertools import combinations, product
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest

from environments.shared.surface_bounds import edge_crossings, mesh_points, skin_bounds, transverse_section
from examples.stegosaurus_stenops.build import MODEL_PATH
from examples.stegosaurus_stenops.validate import FEET, summarize, trial
from examples.stegosaurus_stenops.walk import PERIOD, START, WalkController

#: Best value, lowest, highest, and how close the model comes to the best value.
PROPORTIONS = {
    # The skeleton as it stands.
    "hip joints above the ground": (1.48, 1.45, 1.51, 0.001),
    "shoulder joints above the ground": (0.842, 0.76, 0.90, 0.001),
    "shoulder joints ahead of the hip joints": (1.34, 1.27, 1.42, 0.001),
    "between the hip joints": (0.518, 0.50, 0.54, 0.001),
    "between the shoulder joints": (0.56, 0.46, 0.60, 0.001),
    "hip joint to knee joint": (0.767, 0.75, 0.78, 0.001),
    "knee joint to ankle joint": (0.520, 0.515, 0.537, 0.001),
    "shoulder joint to elbow joint": (0.355, 0.345, 0.365, 0.001),
    "elbow joint to wrist joint": (0.3845, 0.375, 0.395, 0.001),
    "ankle joints above the ground": (0.205, 0.18, 0.21, 0.001),
    "wrist joints above the ground": (0.175, 0.155, 0.18, 0.001),
    "inside angle of the knee": (165, 160, 172, 1),
    "inside angle of the elbow": (135, 110, 145, 1),
    "knee ahead of the hip joint": (0.051, 0, 0.10, 0.01),
    "elbow behind the shoulder joint": (0.207, 0.16, 0.25, 0.01),
    # The legs of the model bend in upright planes. Those of the skeleton stand a little askew.
    "ankles beside the midline": (0.285, 0.21, 0.29, 0.03),
    "wrists beside the midline": (0.27, 0.25, 0.31, 0.02),
    # The outline.
    "beak to tail tip": (5.70, 5.5, 6.0, 0.001),
    "beak ahead of the hip joints": (2.815, 2.70, 2.85, 0.001),
    "beak above the ground": (1.085, 0.6, 1.3, 0.001),
    "tail tip behind the hip joints": (2.885, 2.80, 2.95, 0.001),
    "tail tip above the ground": (1.529, 1.3, 1.9, 0.001),
    "middle of the tail 1.24 m behind the hip joints": (1.613, 1.50, 1.72, 0.01),
    "top of the back": (1.895, 1.86, 1.92, 0.01),
    "lowest place of the belly": (0.696, 0.62, 0.80, 0.01),
    "greatest width, over the front corners of the hip blades": (1.322, 1.28, 1.36, 0.01),
    "greatest width ahead of the hip joints": (0.50, 0.45, 0.55, 0.03),
    "width of the head": (0.184, 0.176, 0.196, 0.005),
    "highest plate above the ground": (2.38, 2.30, 2.45, 0.01),
    # The published weight of this animal is the lowest of the range. The two published bodies have their center of mass
    # 0.381 and 0.428 ahead of the hip joints and 0.134 and 0.178 below them. The flesh of the cuts below gives the values
    # here with the published densities.
    "weight": (1560, 1560, 2120, 0.01),
    "each hind limb": (91, 53, 109, 1),
    "each forelimb": (41, 36, 41, 1),
    "head": (6, 5, 8, 1),
    "center of mass ahead of the hip joints": (0.383, 0.38, 0.43, 0.005),
    "center of mass below the hip joints": (0.234, 0.13, 0.25, 0.005),
}
#: Cuts through tail, trunk and neck at x: lowest and highest point, greatest width, area in square meters.
CUTS = {
    -2.20: (1.441, 1.688, 0.116, 0.0239),
    -1.60: (1.405, 1.796, 0.196, 0.0635),
    -1.00: (1.368, 1.860, 0.318, 0.1196),
    -0.60: (1.288, 1.892, 0.476, 0.2130),
    -0.20: (1.055, 1.895, 1.004, 0.5706),
    0.05: (0.965, 1.852, 1.024, 0.6945),
    0.20: (0.905, 1.828, 0.956, 0.7244),
    0.50: (0.812, 1.799, 1.322, 0.9308),
    0.66: (0.778, 1.777, 1.046, 0.8491),
    0.95: (0.728, 1.706, 0.976, 0.7511),
    1.25: (0.696, 1.570, 0.868, 0.6137),
    1.50: (0.730, 1.392, 0.620, 0.3344),
    1.86: (0.884, 1.200, 0.316, 0.0790),
    2.15: (0.984, 1.262, 0.236, 0.0519),
}
#: Half widths of four of these cuts at shares of their height, from the belly to the back. They show the shelf of the hip
#: blades under a back shaped like a roof, the narrower flank below it, and the upper edge of the shoulder blades.
SHARES = (0.1, 0.25, 0.5, 0.7, 0.8, 0.9)
SHAPES = {
    -0.20: (0.2890, 0.4057, 0.5025, 0.3675, 0.2533, 0.1394),
    0.50: (0.3966, 0.4773, 0.5438, 0.6596, 0.5869, 0.3110),
    1.10: (0.3128, 0.4311, 0.4608, 0.4139, 0.4093, 0.3428),
    1.25: (0.2853, 0.3962, 0.4318, 0.3897, 0.3506, 0.3076),
}
#: Cuts through the head with its beak and closed mouth: lowest and highest point, greatest width.
HEAD = {
    2.50: (1.085, 1.312, 0.184),
    2.56: (1.086, 1.277, 0.174),
    2.62: (1.086, 1.248, 0.148),
    2.68: (1.077, 1.207, 0.112),
    2.74: (1.061, 1.176, 0.092),
    2.79: (1.056, 1.128, 0.068),
    2.815: (1.074, 1.092, 0.024),
}
#: Middle of the eye and of the nostril: x and z.
FACE = {"orbit": (2.597, 1.192), "iris": (2.597, 1.192), "pupil": (2.597, 1.192), "naris": (2.764, 1.116)}
#: Level cuts through the legs at a height: from front to back and from side to side. The evidence allows 12 percent more or
#: less.
LIMBS = {
    ("lh", 0.72): (0.228, 0.291),
    ("lh", 0.40): (0.190, 0.192),
    ("lh", 0.22): (0.176, 0.219),
    ("lf", 0.72): (0.376, 0.262),
    ("lf", 0.38): (0.202, 0.159),
    ("lf", 0.19): (0.153, 0.212),
}
#: Length and width of the soles with their hooves, and the number of hooves.
SOLES = {"lh": (0.330, 0.297, 3), "lf": (0.195, 0.290, 2)}
#: The plates, counted from the head: middle of the lower edge, by how many degrees this edge rises to the front and the
#: blade leans outward, the rear end, front end and height of the blade from there, its area from the side, how deep the
#: middle of the lower edge lies in the hide, and the median thickness at 15, 50 and 90 percent of the height.
PLATES = [
    ((2.399, -0.012, 1.297), 14.4, 5, -0.021, 0.024, 0.099, 0.0037, 0.032, (0.0082, 0.0060, 0.0019)),
    ((2.351, 0.012, 1.280), 16.7, 5, -0.025, 0.022, 0.109, 0.0043, 0.037, (0.0087, 0.0082, 0.0039)),
    ((2.299, -0.014, 1.266), 17.1, 5, -0.024, 0.030, 0.109, 0.0046, 0.036, (0.0105, 0.0078, 0.0018)),
    ((2.242, 0.013, 1.247), 17.2, 6, -0.030, 0.027, 0.121, 0.0056, 0.039, (0.0094, 0.0069, 0.0033)),
    ((2.158, -0.020, 1.226), 16.3, 8, -0.113, 0.049, 0.118, 0.0135, 0.034, (0.0281, 0.0173, 0.0044)),
    ((2.034, 0.019, 1.191), 13.2, 15, -0.102, 0.083, 0.125, 0.0184, 0.034, (0.0172, 0.0110, 0.0027)),
    ((1.882, -0.017, 1.150), 3.9, 14, -0.100, 0.099, 0.262, 0.0366, 0.052, (0.0106, 0.0070, 0.0035)),
    ((1.704, 0.018, 1.167), -15.9, 13, -0.145, 0.138, 0.353, 0.0694, 0.066, (0.0155, 0.0078, 0.0057)),
    ((1.479, -0.010, 1.302), -35.3, 14, -0.192, 0.184, 0.461, 0.1158, 0.082, (0.0105, 0.0080, 0.0055)),
    ((1.161, 0.012, 1.516), -24.4, 13, -0.216, 0.257, 0.496, 0.1433, 0.090, (0.0203, 0.0138, 0.0102)),
    ((0.730, -0.012, 1.675), -12.6, 15, -0.219, 0.269, 0.469, 0.1520, 0.082, (0.0150, 0.0083, 0.0042)),
    ((0.253, 0.014, 1.734), -6.0, 14, -0.276, 0.188, 0.487, 0.1658, 0.084, (0.0160, 0.0094, 0.0041)),
    ((-0.257, -0.024, 1.783), 1.4, 11, -0.381, 0.203, 0.616, 0.2294, 0.092, (0.0109, 0.0119, 0.0064)),
    ((-0.774, 0.020, 1.783), 3.7, 13, -0.303, 0.297, 0.580, 0.2456, 0.092, (0.0205, 0.0141, 0.0105)),
    ((-1.260, -0.019, 1.733), 6.8, 13, -0.284, 0.162, 0.530, 0.1484, 0.084, (0.0201, 0.0087, 0.0049)),
    ((-1.672, 0.023, 1.719), 6.8, 11, -0.253, 0.175, 0.373, 0.1173, 0.061, (0.0239, 0.0121, 0.0055)),
    ((-1.988, -0.023, 1.689), 11.8, 12, -0.151, 0.121, 0.239, 0.0438, 0.037, (0.0134, 0.0085, 0.0050)),
    ((-2.182, 0.023, 1.654), 13.2, 8, -0.127, 0.079, 0.169, 0.0248, 0.028, (0.0175, 0.0109, 0.0043)),
    ((-2.324, -0.022, 1.632), 13.5, 6, -0.067, 0.048, 0.096, 0.0084, 0.018, (0.0070, 0.0079, 0.0040)),
]
#: The body that carries the vertebra below the middle of each plate, and the last link of the tail for all four spikes.
CARRIERS = dict.fromkeys(range(1, 9), "neck") | dict.fromkeys(range(9, 14), "torso")
CARRIERS |= {14: "tail_1", 15: "tail_2", 16: "tail_2", 17: "tail_3", 18: "tail_3", 19: "tail_4"}
#: The front and the rear pair of tail spikes: tip of the left one, length of the bone, how much of it stands out of the
#: hide, by how many degrees it rises and points outward from the tail, and its width from front to back and from side to
#: side at 15, 50 and 90 percent of its length from the foot.
SPIKES = {
    1: ((-2.599, 0.315, 1.756), 0.378, 0.365, 25, 57, ((0.090, 0.061), (0.056, 0.047), (0.029, 0.025))),
    2: ((-2.829, 0.226, 1.730), 0.348, 0.337, 28, 41, ((0.047, 0.052), (0.038, 0.038), (0.025, 0.022))),
}
#: Centers (x, z) of the two vertebrae before and behind each joint of neck and tail in the standing pose.
VERTEBRAE = {
    "neck": ((1.506, 1.139), (1.404, 1.198)),  # last of the neck, first of the back
    "tail_1": ((-0.459, 1.579), (-0.521, 1.584)),  # tail vertebrae 5 and 6
    "tail_2": ((-1.107, 1.616), (-1.172, 1.615)),  # 14 and 15
    "tail_3": ((-1.819, 1.590), (-1.880, 1.590)),  # 24 and 25
    "tail_4": ((-2.251, 1.574), (-2.308, 1.570)),  # 32 and 33
}
#: Inside angles at both stops.
STOPS = {"lh": (60, 175), "lf": (60, 170)}
#: Weight of each body from the volumes of the reconstructed animal and the densities of Dempsey et al.
PARTS = {
    "torso": 1013.0,
    "neck": 89.2,
    "tail_1": 110.4,
    "tail_2": 57.6,
    "tail_3": 14.8,
    "tail_4": 9.8,
    "lh_upper": 62.0,
    "lh_lower": 18.7,
    "lh_foot": 10.7,
    "lf_upper": 23.3,
    "lf_lower": 10.5,
    "lf_foot": 7.4,
}
#: Share of the weight on the hind feet at rest: lowest, highest.
HIND_LOAD = (0.61, 0.70)
#: Share of critical damping in the joints of neck and tail, kept from the first version of the body.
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
#: How far the hidden bodies may lie inside the hide and stand out of it. A row of ellipsoids cannot follow the hide more
#: closely where two of them meet.
HIDDEN_WITHIN_M, HIDDEN_BEYOND_M = 0.20, 0.10
MIRROR = np.array([1, -1, 1])


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """Every joint at zero: the pose of the evidence."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def place(data, body):
    """Joint of a body, forward from the hip joints."""
    return data.body(body).xpos - [data.body("lh_upper").xpos[0], 0, 0]


def skin_triangles(model, name, vertices):
    """Corners of the triangles of one skin, out of the vertices of all skins."""
    skin = model.skin(name)
    points = np.array(vertices, float).reshape(-1, 3)[skin.vertadr[0] :][: skin.vertnum[0]]
    return points[model.skin_face[skin.faceadr[0] :][: skin.facenum[0]]]


def mesh_triangles(model, data, name):
    """Corners of the triangles of one drawn mesh."""
    geom = model.geom(name)
    mesh = model.mesh(geom.dataid[0])
    return mesh_points(model, data, geom.id)[model.mesh_face[mesh.faceadr[0] :][: mesh.facenum[0]]]


@pytest.fixture(scope="module")
def drawn(model, standing):
    """Triangles of each drawn mesh and skin in the standing pose, forward from the hip joints."""
    hips = [standing.body("lh_upper").xpos[0], 0, 0]
    meshes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    surfaces = {name: mesh_triangles(model, standing, name) for name in (model.geom(i).name for i in meshes)}
    for name in (model.skin(i).name for i in range(model.nskin)):
        surfaces[name] = skin_triangles(model, name, model.skin_vert)
    return {name: triangles - hips for name, triangles in surfaces.items()}


@pytest.fixture(scope="module")
def hide(drawn):
    """The drawn trunk, neck and tail."""
    return drawn["axial_hide"]


def crossings(triangles, axis, value):
    """Where the edges of triangles cross a plane."""
    return edge_crossings(triangles.reshape(-1, 3), np.roll(triangles, -1, axis=1).reshape(-1, 3), axis, value)


def inside(points, triangles):
    """Which points a closed surface holds. Seen from such a point, its triangles cover the full sphere."""
    turns = []
    for point in points:
        a, b, c = np.moveaxis(triangles - point, 1, 0)
        x, y, z = (np.linalg.norm(side, axis=1) for side in (a, b, c))
        volume = (a * np.cross(b, c)).sum(axis=1)
        solid = np.arctan2(volume, x * y * z + (a * b).sum(1) * z + (b * c).sum(1) * x + (c * a).sum(1) * y)
        turns.append(solid.sum() / (2 * np.pi))
    return np.array(turns) > 0.5


def cut_each_other(one, other):
    """Whether an edge of one surface passes through a triangle of the other."""

    def volume(a, b, c, d):
        return (np.cross(b - a, c - a) * (d - a)).sum(axis=-1)

    # Only triangles in the space that both surfaces share can meet.
    low = np.maximum(one.min(axis=(0, 1)), other.min(axis=(0, 1)))
    high = np.minimum(one.max(axis=(0, 1)), other.max(axis=(0, 1)))
    one, other = (s[((s.min(axis=1) <= high) & (s.max(axis=1) >= low)).all(axis=1)] for s in (one, other))
    for edges, faces in ((one, other), (other, one)):
        start, end = edges.reshape(-1, 1, 3), np.roll(edges, -1, axis=1).reshape(-1, 1, 3)
        a, b, c = np.moveaxis(faces, 1, 0)
        # Both ends lie on different sides of the triangle, and all three of its sides turn the same way round the edge.
        parted = volume(a, b, c, start) * volume(a, b, c, end) < 0
        turns = sum(np.sign(volume(start, end, *side)) for side in ((a, b), (b, c), (c, a)))
        if (parted & (np.abs(turns) == 3)).any():
            return True
    return False


def flat(drawn, number):
    """Triangles of one plate in its own axes, forward along its lower edge, up the blade and through it, and these axes."""
    base, rise, *_ = PLATES[number - 1]
    blade = drawn[f"plate_{number:02d}"] - base
    # Through the blade its points spread least.
    points = blade.reshape(-1, 3)
    through = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][2]
    along = np.array((np.cos(np.radians(rise)), 0, np.sin(np.radians(rise))))
    up = np.cross(through, along)
    axes = np.column_stack((along, up * np.sign(up[2]), through))
    return blade @ axes, axes


def side_area(blade):
    """Area of a plate seen from the side. Its two faces cover it twice."""
    return np.abs(np.linalg.det(blade[:, 1:, :2] - blade[:, :1, :2])).sum() / 4


def spike(pair, side):
    """Tip of a tail spike and its axes: from the foot to the tip, to its front edge and square to both."""
    tip, _, _, rise, outward, _ = SPIKES[pair]
    rise, outward = np.radians((rise, outward))
    along = np.array((-np.cos(rise) * np.cos(outward), side * np.cos(rise) * np.sin(outward), np.sin(rise)))
    # The front edge points as far forward as it can square to the spike.
    front = (1, 0, 0) - along[0] * along
    front /= np.linalg.norm(front)
    return np.array(tip) * (1, side, 1), np.column_stack((along, front, np.cross(along, front)))


def cut(hide, x):
    """Lowest and highest point, greatest width and area of a cut across the body."""
    ends = transverse_section(hide, x)[..., 1:]
    bottom, top = ends[..., 1].min(), ends[..., 1].max()
    (y1, z1), (y2, z2) = np.moveaxis(ends - [0, (bottom + top) / 2], 0, -1)
    return bottom, top, np.ptp(ends[..., 0]), np.abs(y1 * z2 - y2 * z1).sum() / 2


def inside_angle(data, leg):
    upper, middle, lower = (data.body(f"{leg}_{part}").xpos for part in ("upper", "lower", "foot"))
    thigh, shin = upper - middle, lower - middle
    return np.degrees(np.arccos(thigh @ shin / np.linalg.norm(thigh) / np.linalg.norm(shin)))


@pytest.fixture(scope="module")
def measured(model, standing, hide):
    hip, knee, ankle, shoulder, elbow, wrist = (
        place(standing, f"{leg}_{part}") for leg in ("lh", "lf") for part in ("upper", "lower", "foot")
    )
    forward = [standing.body("lh_upper").xpos[0], 0, 0]
    beak, tail_tip = (standing.site(name).xpos - forward for name in ("snout", "tail_tip"))
    points = hide.reshape(-1, 3)
    widest = points[points[:, 1].argmax()]
    under = points[(points[:, 0] > 0) & (points[:, 0] < shoulder[0])]
    middle_of_tail = np.mean(cut(hide, -1.24)[:2])
    center = standing.subtree_com[model.body("torso").id] - forward
    weight = {model.body(i).name: model.body_mass[i] for i in range(model.nbody)}
    # The compiled model adds the head to the neck, so its weight comes from the file.
    (head,) = ET.parse(MODEL_PATH).iterfind(".//geom[@name='axial_collision_skull']")
    return {
        "hip joints above the ground": hip[2],
        "shoulder joints above the ground": shoulder[2],
        "shoulder joints ahead of the hip joints": shoulder[0],
        "between the hip joints": 2 * hip[1],
        "between the shoulder joints": 2 * shoulder[1],
        "hip joint to knee joint": np.linalg.norm(hip - knee),
        "knee joint to ankle joint": np.linalg.norm(knee - ankle),
        "shoulder joint to elbow joint": np.linalg.norm(shoulder - elbow),
        "elbow joint to wrist joint": np.linalg.norm(elbow - wrist),
        "ankle joints above the ground": ankle[2],
        "wrist joints above the ground": wrist[2],
        "inside angle of the knee": inside_angle(standing, "lh"),
        "inside angle of the elbow": inside_angle(standing, "lf"),
        "knee ahead of the hip joint": knee[0],
        "elbow behind the shoulder joint": shoulder[0] - elbow[0],
        "ankles beside the midline": ankle[1],
        "wrists beside the midline": wrist[1],
        "beak to tail tip": beak[0] - tail_tip[0],
        "beak ahead of the hip joints": beak[0],
        "beak above the ground": beak[2],
        "tail tip behind the hip joints": -tail_tip[0],
        "tail tip above the ground": tail_tip[2],
        "middle of the tail 1.24 m behind the hip joints": middle_of_tail,
        "top of the back": points[:, 2].max(),
        "lowest place of the belly": under[:, 2].min(),
        "greatest width, over the front corners of the hip blades": 2 * widest[1],
        "greatest width ahead of the hip joints": widest[0],
        "width of the head": 2 * points[points[:, 0] > beak[0] - 0.335][:, 1].max(),
        "highest plate above the ground": standing.site("plate_apex").xpos[2],
        "weight": model.body_mass.sum(),
        "each hind limb": sum(weight[f"lh_{part}"] for part in ("upper", "lower", "foot")),
        "each forelimb": sum(weight[f"lf_{part}"] for part in ("upper", "lower", "foot")),
        "head": float(head.attrib["mass"]),
        "center of mass ahead of the hip joints": center[0],
        "center of mass below the hip joints": hip[2] - center[2],
    }


@pytest.mark.parametrize("name", PROPORTIONS)
def test_each_proportion_lies_in_its_range_and_close_to_the_best_value(measured, name):
    best, low, high, close = PROPORTIONS[name]
    assert low - 1e-4 <= measured[name] <= high + 1e-4
    assert measured[name] == pytest.approx(best, abs=close)


@pytest.mark.parametrize("x", CUTS)
def test_the_hide_follows_the_cuts_drawn_round_the_bones(hide, x):
    bottom, top, width, area = cut(hide, x)
    np.testing.assert_allclose((bottom, top, width), CUTS[x][:3], atol=0.01)
    assert area == pytest.approx(CUTS[x][3], rel=0.05)


@pytest.mark.parametrize("x", SHAPES)
def test_hips_and_shoulders_have_the_shape_of_the_bones_under_them(hide, x):
    bottom, top, *_ = cut(hide, x)
    ends = transverse_section(hide, x)[..., 1:]
    for share, width in zip(SHARES, SHAPES[x], strict=True):
        across = edge_crossings(ends[:, 0], ends[:, 1], 1, bottom + share * (top - bottom))
        assert across[:, 0].max() == pytest.approx(width, abs=0.012), share


@pytest.mark.parametrize("x", HEAD)
def test_the_head_has_the_size_of_the_skull_and_the_jaw_under_its_skin(drawn, x):
    ends = np.vstack([crossings(drawn[part], 0, x) for part in ("axial_hide", "upper_beak", "dentary")])
    found = ends[:, 2].min(), ends[:, 2].max(), np.ptp(ends[:, 1])
    np.testing.assert_allclose(found, HEAD[x], atol=0.01)


def test_eyes_and_nostrils_lie_over_the_openings_of_the_skull(standing):
    for (mark, (x, z)), side in product(FACE.items(), "lr"):
        found = standing.geom(f"{side}_{mark}").xpos[[0, 2]] - [standing.body("lh_upper").xpos[0], 0]
        np.testing.assert_allclose(found, (x, z), atol=0.003, err_msg=mark)


@pytest.mark.parametrize("leg, z", LIMBS)
def test_the_legs_are_as_thick_as_the_flesh_round_their_bones(drawn, leg, z):
    ends = crossings(drawn[f"{leg}_hide"], 2, z)
    np.testing.assert_allclose(np.ptp(ends[:, :2], axis=0), LIMBS[leg, z], atol=0.004)


@pytest.mark.parametrize("leg", SOLES)
def test_the_drawn_feet_stand_on_broad_soles_with_hooves_in_front(drawn, hide, leg):
    length, width, count = SOLES[leg]
    skin = drawn[f"{leg}_hide"]
    hooves = [surface for name, surface in drawn.items() if name.startswith((f"{leg}_nail", f"{leg}_ungual"))]
    assert len(hooves) == count
    points = np.vstack((skin, *hooves)).reshape(-1, 3)
    assert 0 < points[:, 2].min() < 0.003
    # The rim of the sole curves up a little, so the lowest three centimeters of the foot count.
    np.testing.assert_allclose(np.ptp(points[points[:, 2] < 0.03][:, :2], axis=0), (length, width), atol=0.012)
    for hoof in hooves:
        ahead = hoof.reshape(-1, 3)[hoof[..., 0].reshape(-1).argsort()]
        assert inside(ahead[[0, -1]], skin).tolist() == [True, False]
    # The leg begins inside the trunk.
    top = skin.reshape(-1, 3)[skin[..., 2].reshape(-1) > skin[..., 2].max() - 0.001]
    assert len(top) > 40 and inside(top, hide).all()


@pytest.mark.parametrize("number", range(1, len(PLATES) + 1))
def test_each_plate_has_the_outline_the_thickness_and_the_place_of_its_bone(model, drawn, hide, number):
    base, _, lean, rear, front, height, area, depth, thickness = PLATES[number - 1]
    assert model.body(model.geom(f"plate_{number:02d}").bodyid[0]).name == CARRIERS[number]
    blade, axes = flat(drawn, number)
    up = axes[:, 1]
    # Plates 8 and 9 lean out a little more, so that they pass each other when the neck is raised and turned.
    assert np.degrees(np.arcsin(up[1])) == pytest.approx(np.sign(base[1]) * lean, abs=2.1 if number in (8, 9) else 0.2)
    low, high = blade.min(axis=(0, 1)), blade.max(axis=(0, 1))
    np.testing.assert_allclose((low[0], high[0], low[1], high[1]), (rear, front, 0, height), atol=0.002)
    assert side_area(blade) == pytest.approx(area, rel=0.04)
    for share, best, close in zip((0.15, 0.5, 0.9), thickness, (0.0025, 0.001, 0.001), strict=True):
        ends = crossings(blade, 1, share * height)
        faces = [ends[ends[:, 2] * face > 0] for face in (-1, 1)]
        steps = np.linspace(ends[:, 0].min(), ends[:, 0].max(), 101)
        sides = [np.interp(steps, *side[side[:, 0].argsort()][:, [0, 2]].T) for side in faces]
        assert np.median(sides[1] - sides[0]) == pytest.approx(best, abs=close), share
    assert inside(base + np.outer((depth - 0.01, depth + 0.01), up), hide).tolist() == [True, False]


def test_no_two_plates_are_alike(drawn):
    blades = [flat(drawn, number)[0] for number in range(1, len(PLATES) + 1)]
    sizes = [(*np.ptp(blade, axis=(0, 1))[:2], side_area(blade)) for blade in blades]
    for one, other in combinations(np.array(sizes), 2):
        assert np.abs(one / other - 1).max() > 0.03


@pytest.mark.parametrize("side", (1, -1))
@pytest.mark.parametrize("pair", SPIKES)
def test_each_tail_spike_has_the_size_the_direction_and_the_place_of_its_bone(model, drawn, hide, pair, side):
    _, length, free, *_, widths = SPIKES[pair]
    tip, axes = spike(pair, side)
    name = f"caudal_spike_{pair}_{'l' if side > 0 else 'r'}"
    assert model.body(model.geom(name).bodyid[0]).name == "tail_4"
    upright = (drawn[name] - tip) @ axes
    points = upright.reshape(-1, 3)
    np.testing.assert_allclose(points[points[:, 0].argmax()], 0, atol=0.001)
    for share, width in zip((0.15, 0.5, 0.9), widths, strict=True):
        ends = crossings(upright, 0, (share - 1) * length)[:, 1:]
        np.testing.assert_allclose(np.ptp(ends, axis=0), width, atol=0.002, err_msg=str(share))
        np.testing.assert_allclose((ends.min(axis=0) + ends.max(axis=0)) / 2, 0, atol=0.004, err_msg=str(share))
    assert inside(tip - np.outer((free - 0.006, free + 0.006), axes[:, 0]), hide).tolist() == [False, True]
    # Left and right spike touch only inside the tail.
    beyond = drawn[name][drawn[name][..., 1] * side <= 0]
    assert len(beyond) and inside(beyond, hide).all()


def test_plates_and_spikes_pass_each_other_and_stay_in_the_hide_up_to_every_stop(model, standing):
    """The neck and all links of the tail bend together."""
    hips = standing.body("lh_upper").xpos * (1, 0, 0)
    roots = {f"plate_{number:02d}": base for number, (base, *_) in enumerate(PLATES, 1)}
    for pair, side in product(SPIKES, (1, -1)):
        tip, axes = spike(pair, side)
        roots[f"caudal_spike_{pair}_{'l' if side > 0 else 'r'}"] = tip - SPIKES[pair][1] * axes[:, 0]
    bodies = {name: model.geom(name).bodyid[0] for name in roots}
    own = {
        name: (roots[name] + hips - standing.xpos[body]) @ standing.xmat[body].reshape(3, 3)
        for name, body in bodies.items()
    }
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin)
    view = mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_DYNAMIC
    for yaw, pitch in product((-1, 0, 1), repeat=2):
        for name in DAMPING_SHARE:
            data.joint(name).qpos[0] = model.joint(name).range[1] * (yaw if name.endswith("yaw") else pitch)
        mujoco.mj_forward(model, data)
        mujoco.mjv_updateScene(model, data, *view, scene)
        moved = [data.xpos[body] + data.xmat[body].reshape(3, 3) @ own[name] for name, body in bodies.items()]
        assert inside(moved, skin_triangles(model, "axial_hide", scene.skinvert)).all(), (yaw, pitch)
        parts = {name: mesh_triangles(model, data, name) for name in roots}
        for one, other in combinations(parts, 2):
            # The feet of a left and a right spike meet inside the tail.
            if one.startswith("plate") or one[:-1] != other[:-1]:
                assert not cut_each_other(parts[one], parts[other]), (one, other, yaw, pitch)


def test_every_drawn_surface_is_closed_and_faces_outward(drawn):
    for name, triangles in drawn.items():
        assert np.linalg.det(triangles - triangles.mean(axis=(0, 1))).sum() > 0, name
        # Every edge joins two triangles that run along it in opposite directions. Points may lie on each other where the
        # pattern has a seam.
        place = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
        edges = np.concatenate([place[:, [0, 1]], place[:, [1, 2]], place[:, [2, 0]]])
        there, back = (set(map(tuple, side)) for side in (edges, edges[:, ::-1]))
        assert there == back and len(there) == len(edges), name


def test_the_skins_are_bound_to_the_joints_where_they_stand(model, standing):
    """The skins of the legs have their own file, so a changed skeleton needs new ones."""
    np.testing.assert_allclose(model.skin_bonebindpos, standing.xpos[model.skin_bonebodyid], atol=1e-4)
    np.testing.assert_allclose(model.skin_bonebindquat, standing.xquat[model.skin_bonebodyid], atol=1e-6)


def test_neck_and_tail_bend_midway_between_two_vertebrae(model, standing, hide):
    hips = standing.body("lh_upper").xpos[0]
    for body, vertebrae in VERTEBRAE.items():
        first, count = model.body(body).jntadr[0], model.body(body).jntnum[0]
        assert count > 0
        for joint in range(first, first + count):
            x, y, z = standing.xanchor[joint] - [hips, 0, 0]
            np.testing.assert_allclose((x, y, z), np.insert(np.mean(vertebrae, axis=0), 1, 0), atol=0.002)
            bottom, top, *_ = cut(hide, x)
            assert bottom < z < top


@pytest.mark.parametrize("leg", STOPS)
def test_knee_and_elbow_stop_where_those_of_a_relative_do(model, leg):
    data = mujoco.MjData(model)
    joint = model.joint(f"{leg}_flex")
    found = []
    for stop in joint.range:
        data.qpos[joint.qposadr[0]] = stop
        mujoco.mj_kinematics(model, data)
        found.append(inside_angle(data, leg))
    np.testing.assert_allclose(sorted(found), STOPS[leg], atol=0.1)


def test_the_hidden_bodies_stay_close_to_the_hide(model, standing, hide):
    """Nine ellipsoids carry the weight of trunk, neck, head and tail, and touch the ground in place of the hide."""
    hips = standing.body("lh_upper").xpos[0]
    bodies = [standing.geom(i) for i in range(model.ngeom) if model.geom(i).name.startswith("axial_collision_")]
    assert len(bodies) == 9
    centers = np.array([body.xpos for body in bodies]) - [hips, 0, 0]
    turns = np.array([body.xmat.reshape(3, 3) for body in bodies])
    radii = np.array([model.geom(body.id).size for body in bodies])
    shapes = np.einsum("nij,nj,nkj->nik", turns, radii**2, turns)
    for x in np.arange(-2.85, 2.75, 0.05):
        ahead = x - centers[:, 0]
        left = 1 - ahead**2 / shapes[:, 0, 0]
        # Where no body is cut, the nearest one stands for the row.
        here = left > 0 if (left > 0).any() else left == left.max()
        share = np.sqrt(np.maximum(left[here], 0))
        width = np.sqrt(shapes[here, 1, 1]) * share
        middle = centers[here, 2] + shapes[here, 0, 2] / shapes[here, 0, 0] * ahead[here]
        height = np.sqrt(shapes[here, 2, 2] - shapes[here, 0, 2] ** 2 / shapes[here, 0, 0]) * share
        bottom, top, whole_width, _ = cut(hide, x)
        out = width.max() - whole_width / 2, (middle + height).max() - top, bottom - (middle - height).min()
        assert -HIDDEN_WITHIN_M < min(out) and max(out) < HIDDEN_BEYOND_M, f"{x:.2f}"


@pytest.mark.parametrize("part", ("upper", "lower"))
@pytest.mark.parametrize("leg", ("lh", "lf"))
def test_the_hidden_shapes_of_the_legs_lie_inside_the_drawn_ones(model, standing, drawn, hide, leg, part):
    """Capsules touch the ground in place of the skin. They stand out of it by less than 4 mm."""
    guard = standing.geom(f"{leg}_{part}_guard")
    size = model.geom(guard.id).size - [0.004, 0, 0]
    turns = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    points = [(size[0] * np.cos(turn), size[0] * np.sin(turn), h * size[1]) for turn in turns for h in (-1, 0, 1)]
    points = points @ guard.xmat.reshape(3, 3).T + guard.xpos - [standing.body("lh_upper").xpos[0], 0, 0]
    assert (inside(points, drawn[f"{leg}_hide"]) | inside(points, hide)).all()


def test_each_body_has_the_weight_of_its_flesh_bones_and_plates(model):
    """The hand is lighter because the model has it straight ahead, and the evidence measures the box round a turned one."""
    for body, weight in PARTS.items():
        assert model.body(body).mass[0] == pytest.approx(weight, rel=0.03, abs=0.7), body


def test_two_thirds_of_the_weight_rest_on_the_hind_feet(model):
    at_rest = summarize(trial(model, walking=False, seconds=4), walking=False, start=2.0)
    assert HIND_LOAD[0] <= at_rest["hind_load_fraction"] <= HIND_LOAD[1]


def test_the_springs_of_neck_and_tail_follow_the_weight_they_hold(model, standing):
    inertia = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, standing, inertia)
    sprung = [model.joint(i).name for i in range(model.njnt) if model.jnt_stiffness[i] > 0]
    assert sorted(sprung) == sorted(DAMPING_SHARE)
    for name, share in DAMPING_SHARE.items():
        joint = model.joint(name)
        turn, stiffness = joint.dofadr[0], joint.stiffness[0]
        if name.endswith("pitch"):
            assert 1.9 < np.degrees(abs(standing.qfrc_bias[turn]) / stiffness) < 2.5, name
        critical = 2 * np.sqrt(stiffness * inertia[turn, turn])
        assert joint.damping[0] / critical == pytest.approx(share, abs=0.01), name


def test_every_foot_reaches_its_place_over_the_whole_walk(model):
    """Settling, the first steps and three full strides, without a joint closer than 5 degrees to its stop."""
    data = mujoco.MjData(model)
    controller = WalkController(model)
    low, high = np.moveaxis(model.jnt_range[model.dof_jntid[controller.vidx]], -1, 0)
    for time in np.arange(0, START + 4 * PERIOD, 0.02):
        feet, root, *_ = controller._trajectory(time)
        angles = controller._targets(feet, root)
        assert np.degrees(np.minimum(angles - low, high - angles)).min() > 5, time
        data.qpos[:3] = root
        data.qpos[controller.qidx] = angles
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(data.site_xpos[controller.sites], feet, atol=0.001, err_msg=f"{time:.2f} s")


def test_the_left_and_the_right_side_are_mirror_images(model, standing):
    def turned(turn, size):
        return turn @ np.diag(size) @ turn.T

    pairs = [(leg, leg.replace("l", "r", 1)) for leg in FEET if leg.startswith("l")]
    for left, right in ((f"{a}_{part}", f"{b}_{part}") for a, b in pairs for part in ("upper", "lower", "foot")):
        one, other = model.body(left), model.body(right)
        np.testing.assert_allclose(standing.body(right).xpos, standing.body(left).xpos * MIRROR, atol=1e-9)
        np.testing.assert_allclose(standing.body(right).xipos, standing.body(left).xipos * MIRROR, atol=1e-6)
        assert other.mass[0] == pytest.approx(one.mass[0], rel=1e-6)
        inertia = [turned(standing.body(name).ximat.reshape(3, 3), model.body(name).inertia) for name in (left, right)]
        np.testing.assert_allclose(inertia[1], inertia[0] * np.outer(MIRROR, MIRROR), atol=1e-4, err_msg=left)
        for joint in range(one.jntnum[0]):
            ranges = model.jnt_range[[one.jntadr[0] + joint, other.jntadr[0] + joint]]
            np.testing.assert_array_equal(*ranges)
    for name in ("neck", "tail_1", "tail_2", "tail_3", "tail_4"):
        assert standing.body(name).xpos[1] == 0
    # The plates stand in turn left and right, and both rows weigh about the same.
    assert abs(standing.subtree_com[model.body("torso").id][1]) < 0.002


def test_drawn_and_hidden_shapes_of_left_and_right_are_mirror_images(model, standing, drawn):
    shapes = {name: triangles.reshape(-1, 3) for name, triangles in drawn.items()}
    kinds = mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CAPSULE
    for geom in np.flatnonzero(np.isin(model.geom_type, kinds)):
        shapes[model.geom(geom).name] = skin_bounds(model, standing, geom)
    other = {"l": "r", "r": "l"}
    for name, points in shapes.items():
        if name.startswith("plate_") or name == "trunk_armour_inertia":  # The plates stand in turn left and right.
            continue
        if name[-2:] in ("_l", "_r"):
            twin = name[:-1] + other[name[-1]]
        else:
            twin = other[name[0]] + name[1:] if name.split("_")[0] in ("l", "r", *FEET) else name
        mirrored, points = np.sort(shapes[twin] * MIRROR, axis=0), np.sort(points, axis=0)
        np.testing.assert_allclose(points, mirrored, atol=2e-5, err_msg=name)
