"""Generate the life-size, fixed-base octopus and its three-tendon arm. Its lengths stand in proportions.py.

Run python -m examples.keuppia_levante.build with the test extras.
"""

from math import cos, pi, radians, sin
from pathlib import Path
from xml.etree import ElementTree as ET

from .proportions import (
    ARM_ANGLES,
    ARM_LENGTH_MM,
    BODY_CENTER,
    BODY_SEMI_AXES,
    ROOT_RADIUS_MM,
    arm_radius_mm,
    arm_root,
)
from .surface import add_integument

MODEL_PATH = Path(__file__).with_name("model.xml")
ARM_LENGTH = ARM_LENGTH_MM / 1000
ROOT_RADIUS = ROOT_RADIUS_MM / 1000
LINKS = 10
LENGTH = ARM_LENGTH / LINKS
ACTIVE_LINKS = 8
CHANNELS = ("A", "B", "C")
# A joint stands for the bending of the tissue along one link. A shorter piece of the same tissue bends less under the
# same moment, so stiffness and damping go with one over the length of a link. The laws in add_arm hold for links of
# 20.2 mm, and this factor carries them over to the present ones. The pulls of the dry trial in validate.py take it too.
JOINT_SCALE = 0.0202 / LENGTH


def numbers(*values: float) -> str:
    return " ".join(f"{value:.8g}" for value in values)


def millimeters(*values: float) -> str:
    """Lengths of the table in the meters of the MJCF."""
    return numbers(*(value / 1000 for value in values))


def arm_radius(distance: float) -> float:
    return arm_radius_mm(1000 * distance) / 1000


def rest_yaw(arm: int, link: int) -> float:
    """Molded-in curl of a passive arm, mirrored between left and right. arm0 is molded straight.

    The resting fan is a display pose, not an inferred articulation of the fossil.
    """
    if arm == 0 or link == 0:
        return 0.0
    side, pair = (1, arm) if arm < 4 else (-1, 7 - arm)
    # The outer halves of neighboring arms curl in opposite directions.
    turn = -1 if pair % 2 else 1
    return side * (0.065 * sin(link * 0.7 + pair) + turn * 0.125 * max(0, link - 4))


def guide(body: ET.Element, arm_point: str, x: float, radius: float) -> None:
    for index, channel in enumerate(CHANNELS):
        angle = 2 * pi * index / 3
        ET.SubElement(
            body, "site", name=f"guide_{arm_point}_{channel}", pos=numbers(x, radius * cos(angle), radius * sin(angle))
        )


def add_arm(crown: ET.Element, arm: int) -> None:
    # Every arm points away from the mouth, except arm0. The arm of the trial points straight ahead, although its root
    # stands 6.9 mm left of the midline.
    root = ET.SubElement(
        crown,
        "body",
        name=f"arm{arm}_root",
        pos=millimeters(*arm_root(arm)),
        euler=numbers(0, 0, 0 if arm == 0 else radians(ARM_ANGLES[arm])),
    )
    # Each path starts on the fixed fixture, upstream of the first bending joint.
    if arm == 0:
        guide(root, "root", -0.002, ROOT_RADIUS * 0.60)
    parent = root
    for i in range(LINKS):
        radius = arm_radius((i + 0.5) * LENGTH)
        link = ET.SubElement(
            parent,
            "body",
            name=f"arm{arm}_{i}",
            pos=numbers(LENGTH if i else 0, 0, 0),
            euler=numbers(0, 0, rest_yaw(arm, i)),
        )
        stiffness = JOINT_SCALE * (0.010 * (radius / ROOT_RADIUS) ** 3 + 0.00045)
        damping = JOINT_SCALE * (0.0004 * radius / ROOT_RADIUS + 0.00002)
        for name, axis in (("yaw", "0 0 1"), ("pitch", "0 1 0")):
            ET.SubElement(
                link,
                "joint",
                name=f"arm{arm}_{i}_{name}",
                axis=axis,
                range="-.8 .8",
                stiffness=numbers(stiffness),
                damping=numbers(damping),
            )
        # Mass is assigned per segment from a tapered cylinder approximation.
        mass = pi * radius**2 * LENGTH * 1050
        ET.SubElement(
            link,
            "geom",
            name=f"arm{arm}_{i}_skin",
            type="capsule",
            group="3",
            mass=numbers(mass),
            size=numbers(radius),
            contype="2",
            conaffinity="3",
            fromto=numbers(radius * 0.6, 0, 0, LENGTH - radius * 0.6, 0, 0),
        )
        if arm == 0 and i < ACTIVE_LINKS:
            guide(link, str(i), LENGTH * 0.95, arm_radius((i + 0.95) * LENGTH) * 0.60)
        parent = link
    ET.SubElement(parent, "site", name=f"arm{arm}_tip", pos=numbers(LENGTH, 0, 0))


def build_model() -> ET.ElementTree:
    root = ET.Element("mujoco", model="Keuppia levante tabletop robot reference")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=".002", integrator="implicitfast", cone="elliptic")
    ET.SubElement(root, "statistic", center=".015 0 .01", extent=".36")
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "joint", armature=".00000006")
    ET.SubElement(defaults, "geom", friction=".5 .002 .0001", solref=".008 1", condim="3")
    ET.SubElement(defaults, "site", type="sphere", size=".0005", rgba="0 0 0 0", group="3")
    decoration = ET.SubElement(defaults, "default", {"class": "visual"})
    ET.SubElement(decoration, "geom", contype="0", conaffinity="0", mass="0")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", azimuth="120", elevation="-40", offwidth="960", offheight="720")
    ET.SubElement(visual, "map", znear=".002")
    ET.SubElement(visual, "quality", shadowsize="4096")
    ET.SubElement(visual, "headlight", ambient=".38 .40 .43", diffuse=".30 .30 .28", specular=".12 .12 .12")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", name="rim", rgba=".16 .22 .23 1", specular=".20", shininess=".16")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-.3 -.4 .8", dir=".2 .35 -1", directional="true", diffuse=".66 .62 .58")
    ET.SubElement(
        world,
        "light",
        pos=".14 .2 .45",
        dir="-.3 -.4 -1",
        directional="true",
        diffuse=".19 .21 .24",
        specular=".08 .08 .08",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "geom",
        name="background",
        type="plane",
        size="1 1 .02",
        pos="0 0 -.035",
        rgba=".27 .31 .31 1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        world,
        "geom",
        name="plinth",
        type="box",
        pos=".035 0 -.018",
        size=".209 .215 .017",
        material="rim",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        world,
        "geom",
        name="deck",
        type="box",
        pos=".035 0 -.002",
        size=".205 .211 .002",
        rgba=".44 .47 .46 1",
        contype="1",
        conaffinity="2",
    )
    ET.SubElement(world, "camera", name="exhibit", pos=".14 -.46 .41", xyaxes=".97 .24 0 -.16 .65 .74", fovy="39")
    ET.SubElement(world, "camera", name="overhead", pos=".025 0 .61", xyaxes="1 0 0 0 1 0", fovy="43")
    ET.SubElement(
        world, "camera", name="portrait", pos=".072 -.206 .118", xyaxes=".911 .413 0 -.146 .322 .935", fovy="32"
    )
    crown = ET.SubElement(world, "body", name="arm_crown", pos="0 0 .010")
    ET.SubElement(
        crown,
        "geom",
        {"class": "visual"},
        name="mantle",
        type="ellipsoid",
        pos=millimeters(*BODY_CENTER),
        size=millimeters(*BODY_SEMI_AXES),
        group="3",
    )
    rear = BODY_CENTER[0] - BODY_SEMI_AXES[0], *BODY_CENTER[1:]
    ET.SubElement(crown, "site", name="mantle_rear", pos=millimeters(*rear))
    for arm in range(len(ARM_ANGLES)):
        add_arm(crown, arm)
    tendon = ET.SubElement(root, "tendon")
    actuator = ET.SubElement(root, "actuator")
    for channel in CHANNELS:
        path = ET.SubElement(tendon, "spatial", name=f"line_{channel}", width=".00015", rgba="0 0 0 0")
        for point in ("root", *map(str, range(ACTIVE_LINKS))):
            ET.SubElement(path, "site", site=f"guide_{point}_{channel}")
        # Negative gear maps a positive force command to a tensile force on the path.
        ET.SubElement(actuator, "motor", name=f"pull_{channel}", tendon=f"line_{channel}", gear="-1", ctrlrange="0 1.8")
    add_integument(root, LINKS)
    ET.indent(root)
    return ET.ElementTree(root)


def write_model(path: Path = MODEL_PATH) -> None:
    root = build_model().getroot()
    assert root is not None
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


if __name__ == "__main__":
    write_model()
