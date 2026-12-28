"""The anatomical Allosaurus keeps the evidence-based proportions of an adult the size of USNM 4734, at life size.

The numbers below are in meters, kilograms and degrees. They repeat the evidence, so that the check runs without it.
docs/reviews/ALLOSAURUS_ADULT_PROPORTIONS_2026_12.md lists it in full. "Measured" means read from a source, "estimated"
means scaled or computed from one, and "chosen" means that no source settles it.

- The animal. Gilmore 1920 (Bulletin of the United States National Museum 110) describes skull, spine, hips, arm and leg
  of USNM 4734. Its thigh bone is 0.770 long, measured straight (0.750 to 0.805, estimated). The front of the lower
  jaw, the ribs, most of the tail and the claws of toes II to IV are scaled from other animals of the species (Madsen
  1976, Utah Geological and Mineral Survey Bulletin 109). The outline of the flesh follows a skeletal drawing of the
  relative Allosaurus jimmadseni (Chure and Loewen 2020, PeerJ 8:e7803, Fig. 3E).
- Leg joints. Joint centers lie inside the bones, so the distance between two joints is not the length of the bone
  between them. The hip turns 0.052 below the top of the femur and the knee 0.048 above its lower end, so hip and knee
  are 0.670 apart. The shank is longer than its tibia of 0.690, because the knee lies inside the femur. The metatarsus
  is longer than metatarsal III of 0.327, because the ankle lies inside the ankle bones. Until December 2026 the joints
  stood about as far apart as the whole bones of a larger animal are long: 0.880, 0.730 and 0.375, UUVP 6000 in Persons
  and Currie 2016 (Scientific Reports 6:19828).
- Leg pose: estimated from the pose that fits the struts in the leg bones of a tyrannosaur best (Bishop et al. 2018,
  PeerJ 6:e5777). The evidence draws thigh, shank and metatarsus at 25, -25 and 13 degrees. The leg of the model is
  turned back by 1.8 degrees as a whole, so that the center of mass stands 0.099 ahead of the rear edge of the support.
  As drawn it would stand 0.052 ahead of it.
- Distance between the hips: measured on the sacrum. The knees stand far enough apart to pass the foot of the pubis,
  which is 0.185 wide. The distance between the feet is chosen.
- Weight: the volume of the flesh at 1,060 kg/m3 for hips, tail and legs, 990 for the head, 930 for the neck and 740 for
  chest and belly (after Snively et al. 2019, PeerJ 7:e6432). The range holds the best values of the volume models of
  USNM 4734 in that paper and of two Allosaurus jimmadseni, brought to this size (Bates et al. 2009, Palaeontologia
  Electronica 12(3):14A; Dempsey et al. 2025, Biological Reviews 100:1829). The tail has 29 percent of the weight here
  and 19 to 21 percent in those two.
- Joint limits: estimated from the bare leg bones of Coelophysis (Manafzadeh et al. 2021, PNAS 118:e2023513118) or
  chosen. The walk that they have to allow is estimated for 1.33 m/s, far faster than the scripted one.
- Neck pose: estimated from the neck of MOR 693 (Snively et al. 2013, Palaeontologia Electronica 16(2):11A). Spread of
  the toes: estimated from footprints (Razzolini et al. 2017, PLoS ONE 12:e0180289).
"""

import mujoco
import numpy as np
import pytest

from environments.allosaurus_fragilis.anatomical.env import AllosaurusFragilisAnatomicalEnv
from environments.allosaurus_fragilis.scripts import proportions as size

#: Joints and ends at home: ahead of the hips, left of the midline, above the hips.
LEG = ("l_thigh", "l_shin", "l_metatarsus", "l_foot")
JOINTS = {
    "l_thigh": (0.0, 0.120, 0.0),
    "l_shin": (0.2633, 0.192, -0.6124),
    "l_metatarsus": (-0.0691, 0.190, -1.2705),
    "l_foot": (0.0019, 0.190, -1.6289),
    "neck": (1.495, 0.0, 0.088),
    "head": (2.245, 0.0, 0.411),
    "tail_base": (-0.290, 0.0, 0.095),
    "tail_distal": (-1.787, 0.0, -0.018),
}
TIPS = {
    "head_tip": (2.877, 0.0, 0.287),
    "tail_tip": (-4.929, 0.0, -0.030),
    "l_toe_d2": (0.1989, 0.064, -1.7039),
    "l_toe_d3": (0.2889, 0.204, -1.7039),
    "l_toe_d4": (0.1719, 0.328, -1.7039),
    "l_hallux": (-0.0939, 0.034, -1.6529),
}
#: Every row: the model, the range of the evidence, its label and its source. The cuts of the tail count from the hips.
SIZES = {
    "hip to knee": (0.6705, 0.655, 0.695, "estimated", "Madsen 1976, plate 50"),
    "knee to ankle": (0.7373, 0.715, 0.750, "estimated", "Gilmore 1920, p. 71; Madsen 1976, plates 51 and 52"),
    "ankle to base of toe III": (0.3654, 0.350, 0.375, "estimated", "Gilmore 1920, p. 75; Madsen 1976, plate 54"),
    "between the hips": (0.240, 0.220, 0.270, "measured", "Gilmore 1920, plate 10"),
    "between the knees": (0.384, 0.368, 0.460, "estimated", "Gilmore 1920, p. 67 and 69"),
    "between the ankles": (0.380, 0.240, 0.500, "chosen", "none settles it"),
    "between the feet": (0.380, 0.240, 0.500, "chosen", "none settles it"),
    "height of the hips": (1.7033, 1.630, 1.790, "estimated", "Gilmore 1920; Bishop et al. 2018"),
    "height of the base of toe III": (0.0744, 0.065, 0.085, "estimated", "Gilmore 1920; Madsen 1976, plate 54"),
    "height of the first toe": (0.0504, 0.030, 0.120, "estimated", "Gilmore 1920; Madsen 1976, plate 54"),
    "snout to tail tip": (7.806, 6.880, 8.040, "estimated", "Gilmore 1920; Madsen 1976"),
    "hips to neck": (1.495, 1.450, 1.540, "estimated", "Gilmore 1920, p. 43 to 46"),
    "neck above the hips": (0.088, 0.030, 0.160, "estimated", "Gilmore 1920; Snively et al. 2013"),
    "neck to skull": (0.8166, 0.780, 0.850, "estimated", "Gilmore 1920, p. 43"),
    "skull to snout": (0.6368, 0.610, 0.660, "estimated", "Gilmore 1920, p. 25; Madsen 1976"),
    "hips to tail": (0.290, 0.270, 0.310, "estimated", "Gilmore 1920, p. 46 and plate 10"),
    "length of the tail": (4.639, 3.700, 4.860, "estimated", "Madsen 1976; Gilmore 1920"),
    "depth of the trunk": (1.086, 1.050, 1.130, "estimated", "Chure and Loewen 2020, Fig. 3E; Gilmore 1920"),
    "width of the trunk": (0.624, 0.540, 0.760, "estimated", "Madsen 1976, plates 39 and 40; Bates et al. 2009"),
    "back above the hips": (0.3827, 0.350, 0.420, "estimated", "Gilmore 1920, plates 10 and 13"),
    "belly below the hips": (0.7073, 0.670, 0.740, "estimated", "Gilmore 1920, Fig. 46 and plate 13"),
    "width of the trunk at the hips": (0.500, 0.460, 0.580, "estimated", "Gilmore 1920, plate 10"),
    "neck at its base, depth": (0.530, 0.480, 0.570, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "neck at its base, width": (0.380, 0.320, 0.440, "chosen", "none settles it"),
    "neck at its middle, depth": (0.532, 0.490, 0.580, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "neck at its middle, width": (0.291, 0.240, 0.340, "chosen", "none settles it"),
    "neck at the head, depth": (0.442, 0.380, 0.450, "estimated", "Snively et al. 2013"),
    "neck at the head, width": (0.272, 0.240, 0.300, "estimated", "Gilmore 1920, p. 25"),
    "tail at 0.52, depth": (0.811, 0.746, 0.876, "estimated", "Madsen 1976, plates 28 to 36"),
    "tail at 0.52, width": (0.370, 0.315, 0.425, "estimated", "Bates et al. 2009; Dempsey et al. 2025"),
    "tail at 1.20, depth": (0.488, 0.449, 0.527, "estimated", "Madsen 1976, plates 28 to 36"),
    "tail at 1.20, width": (0.305, 0.260, 0.351, "estimated", "Bates et al. 2009; Dempsey et al. 2025"),
    "tail at 2.05, depth": (0.369, 0.336, 0.403, "estimated", "Madsen 1976, plates 28 to 36"),
    "tail at 2.05, width": (0.248, 0.211, 0.285, "estimated", "Bates et al. 2009; Dempsey et al. 2025"),
    "tail at 3.00, depth": (0.222, 0.200, 0.244, "estimated", "Madsen 1976, plates 28 to 36"),
    "tail at 3.00, width": (0.148, 0.121, 0.174, "estimated", "Bates et al. 2009; Dempsey et al. 2025"),
    "tail at 4.00, depth": (0.148, 0.130, 0.166, "estimated", "Madsen 1976, plates 28 to 36"),
    "tail at 4.00, width": (0.084, 0.067, 0.101, "estimated", "Bates et al. 2009; Dempsey et al. 2025"),
    "thigh at its middle, front to rear": (0.480, 0.432, 0.528, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "thigh at its middle, side to side": (0.314, 0.267, 0.361, "estimated", "Gilmore 1920; Dempsey et al. 2025"),
    "knee, front to rear": (0.260, 0.234, 0.286, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "knee, side to side": (0.216, 0.184, 0.248, "estimated", "Gilmore 1920; Dempsey et al. 2025"),
    "calf, front to rear": (0.316, 0.284, 0.348, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "calf, side to side": (0.220, 0.187, 0.253, "estimated", "Gilmore 1920; Dempsey et al. 2025"),
    "shank above the ankle, front to rear": (0.140, 0.126, 0.154, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "shank above the ankle, side to side": (0.137, 0.121, 0.153, "estimated", "Gilmore 1920; Dempsey et al. 2025"),
    "metatarsus at its middle, front to rear": (0.122, 0.110, 0.134, "estimated", "Chure and Loewen 2020, Fig. 3E"),
    "metatarsus at its middle, side to side": (0.156, 0.140, 0.172, "estimated", "Gilmore 1920; Madsen 1976"),
}
ANGLES = {
    "thigh ahead": (23.27, 15, 32, "estimated", "Bishop et al. 2018"),
    "shank behind": (26.80, 18, 30, "estimated", "Bishop et al. 2018"),
    "metatarsus ahead": (11.21, 8, 20, "estimated", "Bishop et al. 2018"),
    "thigh outward": (6.17, 4, 9, "estimated", "Bishop et al. 2018"),
    "knee": (129.64, 122, 145, "estimated", "Bishop et al. 2018"),
    "ankle": (142.00, 132, 150, "estimated", "Bishop et al. 2018"),
    "toes to metatarsus": (101.21, 98, 110, "estimated", "Bishop et al. 2018"),
    "neck upward": (23.30, 10, 40, "estimated", "Snively et al. 2013"),
    "toe II inward": (15.09, 10, 30, "estimated", "Razzolini et al. 2017"),
    "toe IV outward": (21.18, 14, 31, "estimated", "Razzolini et al. 2017"),
}
#: All of them estimated from the volume of the flesh.
WEIGHTS = {
    "whole animal": (1228.8, 1000, 1700),
    "trunk and arms": (508.6, 400, 640),
    "neck": (85.4, 65, 110),
    "head": (42.4, 36, 50),
    "tail": (356.4, 230, 390),
    "thigh": (78.9, 62, 120),
    "shin": (27.5, 21, 38),
    "metatarsus": (7.5, 6, 9.5),
    "foot": (4.1, 3.2, 6),
}
#: What each joint of the left leg can do: the ends in the model, the limits of the evidence with their label, and what
#: its walk uses.
RANGES = {
    "hip_pitch": ("thigh ahead", (-20.3, 66.8), (-40, 83), "estimated", (2.6, 41.0)),
    "hip_roll": ("leg outward", (-4.8, 30.8), (-5, 30), "chosen", (6.2, 7.9)),
    "knee": ("knee bent", (18.6, 112.0), (5, 135), "estimated", (29.2, 85.0)),
    "ankle": ("ankle bent", (5.3, 101.0), (5, 118), "estimated", (17.1, 85.9)),
    "mtp": ("toes to metatarsus", (74.8, 164.2), (75, 190), "chosen", (97.6, 164.1)),
}
#: The head with its flesh, estimated from the skull (Gilmore 1920, plates 3 and 4; Madsen 1976): ahead of its joint along
#: the tooth row, which points down by HEAD_DOWN, then the lower edge of the jaw and the crest over that line, and half
#: the width.
HEAD_DOWN = np.radians(2.5)
HEAD = (
    (-0.005, -0.267, 0.154, 0.157),
    (0.050, -0.275, 0.151, 0.155),
    (0.125, -0.301, 0.111, 0.144),
    (0.215, -0.299, 0.135, 0.114),
    (0.295, -0.282, 0.109, 0.092),
    (0.385, -0.243, 0.096, 0.087),
    (0.475, -0.228, 0.080, 0.081),
    (0.590, -0.204, 0.027, 0.056),
)


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(AllosaurusFragilisAnatomicalEnv.MODEL_PATH))


@pytest.fixture(scope="module")
def standing(model):
    """The home pose: the skeleton is built in it."""
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def _angle(a, b):
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def _leg_angles(data):
    hip, knee, ankle, toes = (data.body(name).xpos for name in LEG)
    thigh, shank, metatarsus = (
        np.degrees(np.arctan2(low[0] - up[0], up[2] - low[2]))
        for up, low in ((hip, knee), (knee, ankle), (ankle, toes))
    )
    return {
        "thigh ahead": thigh,
        "shank behind": -shank,
        "metatarsus ahead": metatarsus,
        "leg outward": np.degrees(np.arctan2(knee[1] - hip[1], hip[2] - knee[2])),
        "knee bent": thigh - shank,
        "ankle bent": metatarsus - shank,
        "toes to metatarsus": _angle(ankle - toes, data.body("l_foot").xmat.reshape(3, 3)[:, 0]),
    }


@pytest.fixture(scope="module")
def measured(model, standing):
    """Every size, angle and weight: joints and weights from the model, the flesh from the table for skin and shapes."""
    hip, knee, ankle, toes = (standing.body(name).xpos for name in LEG)
    hips, neck, head, tail = (standing.body(name).xpos for name in ("pelvis", "neck", "head", "tail_base"))
    snout, tail_tip = standing.site("head_tip").xpos, standing.site("tail_tip").xpos
    trunk = [row for row in size.STATIONS if size.TAIL_BASE[0] <= row[0] <= size.NECK[0]]
    result = {
        "hip to knee": np.linalg.norm(knee - hip),
        "knee to ankle": np.linalg.norm(ankle - knee),
        "ankle to base of toe III": np.linalg.norm(toes - ankle),
        "between the hips": 2 * hip[1],
        "between the knees": 2 * knee[1],
        "between the ankles": 2 * ankle[1],
        "between the feet": 2 * toes[1],
        "height of the hips": hip[2],
        "height of the base of toe III": toes[2],
        "height of the first toe": standing.site("l_hallux").xpos[2],
        "snout to tail tip": snout[0] - tail_tip[0],
        "hips to neck": neck[0] - hips[0],
        "neck above the hips": neck[2] - hips[2],
        "neck to skull": np.linalg.norm(head - neck),
        "skull to snout": (snout - head) @ [np.cos(HEAD_DOWN), 0, -np.sin(HEAD_DOWN)],
        "hips to tail": hips[0] - tail[0],
        "length of the tail": tail[0] - tail_tip[0],
        "depth of the trunk": max(back - belly for _, back, belly, _, _ in trunk),
        "width of the trunk": max(2 * half for _, _, _, half, _ in trunk),
        "back above the hips": size.station(0.0)[1] - hips[2],
        "belly below the hips": hips[2] - min(belly for _, _, belly, _, _ in trunk),
        "width of the trunk at the hips": 2 * size.station(0.0)[3],
        **_leg_angles(standing),
        "thigh outward": np.degrees(np.arcsin((knee[1] - hip[1]) / np.linalg.norm(knee - hip))),
        "knee": _angle(hip - knee, ankle - knee),
        "ankle": _angle(knee - ankle, toes - ankle),
        "neck upward": np.degrees(np.arctan2(head[2] - neck[2], head[0] - neck[0])),
        "whole animal": model.body("pelvis").subtreemass[0],
        "trunk and arms": model.body("pelvis").mass[0],
        "tail": model.body("tail_base").subtreemass[0],
        **{name: model.body(name).mass[0] for name in ("neck", "head")},
        **{name: model.body(f"l_{name}").mass[0] for name in ("thigh", "shin", "metatarsus", "foot")},
    }
    cuts = {"neck at its base": 1.497, "neck at its middle": 1.87, "neck at the head": 2.13}
    cuts.update({f"tail at {behind:.2f}": -behind for behind in (0.52, 1.20, 2.05, 3.00, 4.00)})
    for name, ahead in cuts.items():
        _, back, belly, half, _ = size.station(ahead)
        result.update({f"{name}, depth": back - belly, f"{name}, width": 2 * half})
    for name, segment, share in (
        ("thigh at its middle", "thigh", 0.5),
        ("knee", "thigh", 1.0),
        ("calf", "shank", 0.25),
        ("shank above the ankle", "shank", 0.8),
        ("metatarsus at its middle", "metatarsus", 0.5),
    ):
        front, rear, inner, outer = _leg_cut(segment, share)
        result.update({f"{name}, front to rear": front + rear, f"{name}, side to side": inner + outer})
    for name, digit, outward in (("toe II inward", 2, -1), ("toe IV outward", 4, 1)):
        ahead, side, _ = standing.site(f"l_toe_d{digit}").xpos - standing.geom(f"l_pad_d{digit}").xpos
        result[name] = np.degrees(np.arctan2(outward * side, ahead))
    return result


def _leg_cut(segment, share):
    """How far the flesh reaches from the line between two joints: front, rear, inner and outer side."""
    shares, *reaches = np.array(size.LEG_FLESH[segment]).T
    return [np.interp(share, shares, reach) for reach in reaches]


def test_every_joint_is_where_the_adults_is(model, standing):
    # The places below are the origins of the bodies, so every joint has to turn about the origin of its body.
    np.testing.assert_allclose(standing.xanchor, standing.xpos[model.jnt_bodyid], atol=1e-6)
    np.testing.assert_array_equal(standing.qpos[7:], 0.0)
    hips = standing.body("pelvis").xpos
    np.testing.assert_allclose(hips, [0, 0, 1.7033], atol=1e-4)
    for name, expected in JOINTS.items():
        np.testing.assert_allclose(standing.body(name).xpos - hips, expected, atol=1e-4, err_msg=name)
    for name, expected in TIPS.items():
        np.testing.assert_allclose(standing.site(name).xpos - hips, expected, atol=1e-4, err_msg=name)


@pytest.mark.parametrize("name", (*SIZES, *ANGLES, *WEIGHTS))
def test_each_proportion_lies_in_the_range_of_the_evidence(measured, name):
    rows, tolerance = next(
        (rows, tolerance) for rows, tolerance in ((SIZES, 6e-4), (ANGLES, 0.01), (WEIGHTS, 1e-6)) if name in rows
    )
    expected, least, most, *_ = rows[name]
    assert measured[name] == pytest.approx(expected, abs=tolerance)
    assert least <= measured[name] <= most


def test_the_shank_is_the_longest_part_of_the_leg(measured):
    """Joint to joint it is 1.10 of the thigh (1.03 to 1.14). Before December 2026 it was 0.84 of it."""
    assert measured["knee to ankle"] / measured["hip to knee"] == pytest.approx(1.10, abs=0.01)
    leg = measured["hip to knee"] + measured["knee to ankle"] + measured["ankle to base of toe III"]
    assert leg == pytest.approx(1.773, abs=1e-3)  # 1.72 to 1.82
    assert 0.92 < measured["height of the hips"] / leg < 0.99


def test_the_weight_is_balanced_over_the_feet(model, standing):
    """Ahead of the hips 0.081 (0 to 0.31), below them 0.139 (0.10 to 0.26), ahead of the base of toe III 0.079 (0.02
    to 0.15). The turning inertia about it is estimated from the same volumes: 171, 1,937 and 1,810 kg m2."""
    center = standing.subtree_com[model.body("pelvis").id]
    np.testing.assert_allclose(center - standing.body("pelvis").xpos, [0.0806, 0.0, -0.1392], atol=1e-4)
    assert abs(center[1]) < 1e-6
    assert center[0] - standing.body("l_foot").xpos[0] == pytest.approx(0.079, abs=1e-3)
    inertia = np.zeros((3, 3))
    for body in range(1, model.nbody):
        axes = standing.ximat[body].reshape(3, 3)
        arm = standing.xipos[body] - center
        inertia += axes @ np.diag(model.body_inertia[body]) @ axes.T
        inertia += model.body_mass[body] * (arm @ arm * np.eye(3) - np.outer(arm, arm))
    np.testing.assert_allclose(np.diag(inertia), [171, 1937, 1810], rtol=2e-3)


@pytest.mark.parametrize("joint", RANGES)
def test_each_joint_allows_the_walk_and_nothing_that_the_bones_forbid(model, joint):
    """An action of 1 reaches the end of a range, so most of them end well inside the limits. See build_anatomy.py."""
    name, expected, limits, _, walk = RANGES[joint]
    data = mujoco.MjData(model)
    ends = []
    for angle in model.joint(f"l_{joint}").range:
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        data.joint(f"l_{joint}").qpos[0] = angle
        mujoco.mj_kinematics(model, data)
        ends.append(_leg_angles(data)[name])
    least, most = sorted(ends)
    assert (least, most) == pytest.approx(expected, abs=0.1)
    assert limits[0] - 1 < least < walk[0]
    assert walk[1] < most < limits[1] + 1


def test_the_right_side_is_the_mirror_image_of_the_left(model, standing):
    mirror = np.array([1, -1, 1])
    for name in LEG:
        left, right = model.body(name), model.body(f"r{name[1:]}")
        np.testing.assert_array_equal(right.pos, left.pos * mirror)
        np.testing.assert_array_equal(right.ipos, left.ipos * mirror)
        np.testing.assert_array_equal(right.inertia, left.inertia)
        assert right.mass[0] == left.mass[0]
    for name in RANGES:
        left, right = (model.joint(f"{side}_{name}").range for side in "lr")
        np.testing.assert_array_equal(right, -left[::-1] if name == "hip_roll" else left)
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if model.geom_contype[geom] and not name.startswith("r_") and name != "floor":
            points = _points(model, standing, name) * mirror
            other = _points(model, standing, f"r{name[1:]}" if name.startswith("l_") else name)
            np.testing.assert_allclose(
                model.geom(f"r{name[1:]}" if name.startswith("l_") else name).size, model.geom(name).size
            )
            gaps = np.abs(points[:, None] - other[None]).max(axis=2)
            assert max(gaps.min(axis=0).max(), gaps.min(axis=1).max()) < 1e-6, name


def _points(model, data, name):
    """The corners of a contact piece in the world, or the middle and the ends of a round shape."""
    geom = model.geom(name)
    if geom.type[0] == mujoco.mjtGeom.mjGEOM_MESH:
        first, count = model.mesh_vertadr[geom.dataid[0]], model.mesh_vertnum[geom.dataid[0]]
        points = model.mesh_vert[first : first + count]
    else:
        points = np.diag(geom.size) if geom.type[0] == mujoco.mjtGeom.mjGEOM_ELLIPSOID else [[0, 0, geom.size[1]]]
        points = np.concatenate([points, np.negative(points)])
    return points @ data.geom(name).xmat.reshape(3, 3).T + data.geom(name).xpos


def _pieces(model, data, body):
    """The triangles in the world of each contact piece of a body."""
    for geom in range(model.body(body).geomadr[0], model.body(body).geomadr[0] + model.body(body).geomnum[0]):
        if model.geom_contype[geom] and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            first, count = model.mesh_faceadr[model.geom_dataid[geom]], model.mesh_facenum[model.geom_dataid[geom]]
            yield _points(model, data, model.geom(geom).name)[model.mesh_face[first : first + count]]


def _cuts(piece, places):
    """The points on the edges of a piece at each of the places along it, at its two ends 0.0001 inside them."""
    start, end = piece.reshape(-1, 3), np.roll(piece, -1, axis=1).reshape(-1, 3)
    first, last = piece[..., 0].min(), piece[..., 0].max()
    for place in places:
        if first - 1e-5 < place < last + 1e-5:
            place = np.clip(place, first + 1e-4, last - 1e-4)
            crossed = (start[:, 0] < place) != (end[:, 0] < place)
            share = (place - start[crossed, 0]) / (end[crossed, 0] - start[crossed, 0])
            yield place, *(start[crossed] + share[:, None] * (end - start)[crossed])[:, 1:].T


def test_the_contact_shapes_have_the_density_of_flesh(model, standing):
    """The pads touch the ground with the underside of the foot only, so their volume is not that of the foot."""
    density = {}
    for body in range(1, model.nbody):
        name = model.body(body).name
        volume = 0.0
        for corners in _pieces(model, standing, name):
            a, b, c = np.moveaxis(corners, 1, 0)
            volume += abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6
        if not name.endswith("_foot"):
            density[name] = model.body_mass[body] / volume
    assert len(density) == 11
    assert 700 < min(density.values()) and max(density.values()) < 1150, density


def test_the_pads_are_no_larger_than_the_flesh_of_the_foot(model):
    """The heel is 0.125 wide at rest, and where their capsules end toes II to IV are 0.066, 0.062 and 0.060 high.

    These sizes are estimated from the footprints of a smaller theropod (Razzolini et al. 2017).
    """
    heel = 2 * model.geom("l_pad").size
    assert 0.110 < heel[1] < 0.128 and heel[0] < 0.130
    for digit, height in ((2, 0.066), (3, 0.062), (4, 0.060)):
        assert height - 0.010 < 2 * model.geom(f"l_pad_d{digit}").size[0] < height + 1e-6


@pytest.mark.parametrize("body", ("pelvis", "neck", "tail_base", "tail_distal"))
def test_the_contact_shapes_of_the_body_stay_close_under_the_skin(model, standing, body):
    """At every row of STATIONS, from which the skin is made as well, they end 0 to 0.08 under it."""
    cuts = 0
    for piece in _pieces(model, standing, body):
        for x, y, z in _cuts(piece, [row[0] for row in size.STATIONS]):
            _, back, belly, half, widest = row = size.station(x)
            gaps = back - z.max(), z.min() - belly, half - y.max()
            assert 0 < min(gaps) and max(gaps) < 0.08, (x, gaps)
            shares = np.where(z > widest, (z - widest) / (back - widest), (z - widest) / (widest - belly))
            assert all(abs(a) < size.half_width(row, share) for a, share in zip(y, shares, strict=True)), x
            cuts += 1
    assert cuts > 5


@pytest.mark.parametrize("part, segment", ((0, "thigh"), (1, "shank"), (2, "metatarsus")))
def test_the_contact_shapes_of_the_leg_stay_close_under_the_skin(model, standing, part, segment):
    """At every row of LEG_FLESH, square to the line between two joints, they end 0 to 0.05 under the skin."""
    upper, lower = (standing.body(name).xpos for name in LEG[part : part + 2])
    along = lower - upper
    length = np.linalg.norm(along)
    forward = np.cross(along, [0, 1, 0]) / np.hypot(along[0], along[2])
    outward = np.cross(forward, along / length)
    cuts = 0
    for piece in _pieces(model, standing, LEG[part]):
        piece = (piece - upper) @ np.array([along / length**2, forward, outward]).T
        for share, a, b in _cuts(piece, [row[0] for row in size.LEG_FLESH[segment]]):
            front, rear, inner, outer = _leg_cut(segment, share)
            gaps = front - a.max(), rear + a.min(), inner + b.min(), outer - b.max()
            assert 0 < min(gaps) and max(gaps) < 0.05, (share, gaps)
            reach = np.abs(a / np.where(a > 0, front, rear)) ** size.LEG_SQUARENESS
            reach += np.abs(b / np.where(b > 0, outer, inner)) ** size.LEG_SQUARENESS
            assert reach.max() < 1, share
            cuts += 1
    assert cuts >= len(size.LEG_FLESH[segment])


def test_the_contact_shape_of_the_head_lies_inside_the_head(model, standing):
    """It is one convex piece, so it ends up to 0.05 under the crest and the jaw muscles."""
    (piece,) = _pieces(model, standing, "head")
    turn = np.array([[np.cos(HEAD_DOWN), 0, -np.sin(HEAD_DOWN)], [0, 1, 0], [np.sin(HEAD_DOWN), 0, np.cos(HEAD_DOWN)]])
    piece = (piece - standing.body("head").xpos) @ turn.T
    assert piece[..., 0].max() < 0.64  # The bones of the snout end at 0.637, the lips a little farther.
    for (_, y, z), (ahead, jaw, crest, half) in zip(_cuts(piece, [row[0] for row in HEAD]), HEAD, strict=True):
        gaps = z.min() - jaw, crest - z.max(), half - y.max()
        assert 0 < min(gaps) and max(gaps) < 0.05, (ahead, gaps)
