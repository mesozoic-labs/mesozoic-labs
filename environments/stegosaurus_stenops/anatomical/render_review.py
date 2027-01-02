"""Draw the present Stegosaurus beside its first body, plot its walk and film it.

Run python -m environments.stegosaurus_stenops.anatomical.render_review from the repository root, with the viz extra. The film also
needs an FFmpeg build with libx264. Name the parts to draw only some of them:

anatomy   both bodies from the right and from the front under the outlines of the scanned skeleton, into docs/reviews
cuts      the same four cuts across both bodies and the scanned skeleton, into docs/reviews
plates    plates and spikes of both bodies alone, from the right and from above, into docs/reviews
standing  both bodies from six sides, into docs/reviews
details   head, shoulder, hips, highest plate, tail spikes and feet of both bodies, into docs/reviews
gait      ground forces, foot clearance and balance of the walk, in the anatomical package
film      the walk and one image of it, into the website checkout named by --site
skeleton  the present body from the right with its bones, most replicas in another color, into the same checkout

The first five parts take the first body from the history of this repository, so a shallow clone has to fetch commit
BASE for them. render.py makes the picture anatomy.jpg, and tools.render_turntables the rotating views and the card.
"""

import argparse
import csv
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import mujoco
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from environments.shared.motion.review_page import (
    EVIDENCE,
    INK,
    MUTED,
    OVERSAMPLE,
    PAGE,
    RULE,
    font,
    page,
    publish,
    strokes,
)
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import HEIGHT, WIDTH, add_site_option, plate, site_checkout
from environments.shared.surface_bounds import mesh_points, transverse_section

from .build import MODEL_PATH
from .render import render_walk
from .validate import FEET, LATERAL_SEQUENCE, proportions, summarize, touchdowns, trial

PARTS = ("anatomy", "cuts", "plates", "standing", "details", "gait", "film", "skeleton")
BASE = "e9f6c797cba41cb1cccbde177730f249fdc9c643"  # the last revision of the first body
BODIES = "First body", "Present body"
FIGURES = REPOSITORY_ROOT / "docs/reviews/stegosaurus_stenops_2026_12"
FILM = "stegosaurus_stenops_anatomical_reference_walk"
H264 = "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart"
POSTER_S = 4.04  # the moment of the film that stands on the page before it plays
SKY, FLOOR = (222, 229, 227), (0.90, 0.92, 0.94)
# The shadow map is centered on the axis of the light, which here passes through the middle of the animal. The map
# reaches SHADOW_REACH meters to each side of it. An edge of the map in the picture leaves dotted marks on the floor.
MIDDLE, SHADOW_REACH = (-0.75, 0.0, 1.0), 25.0
ARMOR = "plate_", "caudal_spike_"
SCAN = "Maidment, Brassey and Barrett 2015, CC BY 4.0"
COLORS = "#b5532c", "#146a94"  # of the first and the present body
BONE, REPLICA = "#efe6cf", "#62a5cf"
LEGS = {"f": ("forefoot", "#146a94"), "h": ("hind foot", "#b5532c")}
#: Places of the cuts, in meters forward from the hip joints.
CUTS = {
    -0.60: "Root of the tail",
    0.05: "Hips",
    0.50: "Front corners of the hip blades",
    0.95: "Ribs",
}


class View(NamedTuple):
    """A camera whose picture spans *span* meters from bottom to top around a target near a landmark.

    It stands far away. A *flat* view keeps one scale for near and far parts.
    """

    landmark: str
    azimuth: float
    elevation: float
    offset: tuple[float, float, float]
    span: float
    only: str | None = None  # the one plate that is drawn
    body: bool = True  # False leaves the plates and spikes alone
    floor: bool = True
    flat: bool = False


# Whole body: azimuth 90 looks at the right side, 180 at the face. The target lies on the midline.
STANDING = {
    "Left": View("hips", -90, -1.5, (-0.15, 0, 1.36), 3.2),
    "Right": View("hips", 90, -1.5, (-0.15, 0, 1.36), 3.2),
    "Front": View("hips", 180, -1.5, (-0.15, 0, 1.36), 3.2),
    "Back": View("hips", 0, -1.5, (-0.15, 0, 1.36), 3.2),
    "Above": View("hips", 90, -89.9, (-0.15, 0, 1.36), 3.2),
    "Three-quarter": View("hips", 140, -14, (0.1, 0, 1.25), 3.4),
}
DETAILS = {
    "Head": View("snout", -90, -2, (-0.20, 0, 0.06), 0.52),
    "Head at an angle": View("snout", -140, -12, (-0.16, 0, 0.05), 0.52),
    "Shoulder and forelimb": View("lf_upper", -120, -8, (0.15, 0, -0.25), 1.6),
    "Hips from behind": View("lh_upper", -20, -14, (0.1, -0.2, -0.45), 2.3),
    "Highest plate from the front, without the others": View(
        "plate_apex", 180, 0, (0, 0.06, -0.33), 0.85, only="plate_13"
    ),
    "Tail spikes": View("tail_tip", -110, -20, (0.45, 0, 0.05), 1.0),
    "Left forefoot": View("lf_sole", -140, -18, (0.05, 0, 0.12), 0.45),
    "Left hind foot": View("lh_sole", -140, -18, (0.02, 0, 0.14), 0.52),
    "Left forefoot from below": View("lf_sole", -90, 89.9, (0.04, 0, 0), 0.42, floor=False),
    "Left hind foot from below": View("lh_sole", -90, 89.9, (0, -0.02, 0), 0.42, floor=False),
}


class Studio:
    """One body in its neutral pose under even light."""

    def __init__(self, path):
        model = self.model = mujoco.MjModel.from_xml_path(str(path))
        model.vis.quality.shadowsize = 8192
        model.vis.map.shadowclip = SHADOW_REACH / model.stat.extent
        key = model.light("key")
        key.pos[:] = MIDDLE - 5 * key.dir
        light = model.vis.headlight
        light.ambient[:], light.diffuse[:], light.specular[:] = 0.40, 0.42, 0.04
        for i in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            pixels = model.tex_data[model.tex_adr[i] :][: model.tex_width[i] * model.tex_height[i] * 3]
            pixels.reshape(-1, 3)[:] = SKY
        model.mat_rgba[model.material("floor_mat").id, :3] = FLOOR
        self.groups = model.geom_group.copy()
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.hips = self.data.body("lh_upper").xpos * (1, 0, 0)
        self.renderers = {}

    def place(self, landmark):
        if landmark == "hips":
            return self.hips
        names = [self.model.site(i).name for i in range(self.model.nsite)]
        return (self.data.site if landmark in names else self.data.body)(landmark).xpos

    def render(self, view, size, shadows=False, ids=False):
        settings = self.model.vis.global_
        if size not in self.renderers:
            settings.offwidth, settings.offheight = size
            self.renderers[size] = mujoco.Renderer(self.model, width=size[0], height=size[1])
        renderer = self.renderers[size]
        settings.orthographic, settings.fovy = view.flat, view.span if view.flat else 6
        camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
        camera.azimuth, camera.elevation = view.azimuth, view.elevation
        camera.lookat[:] = self.place(view.landmark) + view.offset
        camera.distance = 10 if view.flat else view.span / 2 / np.tan(np.deg2rad(3))
        options.geomgroup[0], options.geomgroup[3], options.skingroup[:] = view.floor, 0, view.body
        options.sitegroup[:] = 0
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            hidden = view.only and name.startswith("plate_") and name != view.only
            hidden = hidden or not view.body and not name.startswith(ARMOR)
            self.model.geom_group[i] = 3 if hidden else self.groups[i]
        if ids:
            renderer.enable_segmentation_rendering()
        renderer.update_scene(self.data, camera, options)
        for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
        picture = renderer.render()
        renderer.disable_segmentation_rendering()
        return picture

    def photograph(self, view):
        """The animal under even light. It casts its shadow on the floor alone, which keeps its shape readable."""
        size = 2 * WIDTH, 2 * HEIGHT
        ids = self.render(view, size, ids=True)
        floor = (ids[..., 0] == self.model.geom("ground").id) & (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        picture = np.where(floor[..., None], self.render(view, size, shadows=True), self.render(view, size))
        return Image.fromarray(picture).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    def drawing(self, view, size, heights=()):
        """The flat view at OVERSAMPLE times *size*, with a line behind the animal at each of the *heights*."""
        size = OVERSAMPLE * size[0], OVERSAMPLE * size[1]
        picture, behind = self.render(view, size), self.render(view, size, ids=True)[..., 0] < 0
        for height in heights:
            row = round((view.offset[2] + view.span / 2 - height) * size[1] / view.span)
            line = picture[row - 1 : row + 2]
            line[behind[row - 1 : row + 2]] = (150, 158, 152)
        return Image.fromarray(picture)

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()


def first_model(directory):
    """Write the model of commit BASE into *directory* and return the path of its model."""
    original = Path("examples/stegosaurus_stenops")
    archive = Path(directory) / "base.tar"
    subprocess.run(["git", "-C", str(REPOSITORY_ROOT), "archive", "-o", str(archive), BASE, str(original)], check=True)
    with tarfile.open(archive) as files:
        files.extractall(directory, filter="data")
    return Path(directory) / original / "model.xml"


def bone_outlines():
    """The outlines of the scanned skeleton: for each view a list of closed lines with the names of their parts."""
    with (FIGURES / "bone_outlines.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith("#")))
    outlines = {row["view"]: [] for row in rows}
    for row in rows:
        outlines[row["view"]].append((row["part"], np.array(row["points"].split(), float).reshape(-1, 2)))
    return outlines


def trace(pen, points, color, width, dash=None):
    """A closed line, in dashes of *dash* pixels if given. A pale edge keeps it visible on dark skin."""
    closed = np.vstack([points, points[:2]])
    pen.line(closed.ravel().tolist(), fill=PAGE, width=OVERSAMPLE * (width + 2), joint="curve")
    for piece in strokes(closed, dash, OVERSAMPLE * (dash or 0)):
        pen.line(piece.ravel().tolist(), fill=color, width=OVERSAMPLE * width, joint="curve")


def level_view(studio, side, size, scale, ahead, below, heights):
    """The body from the *side* at *scale* pixels to a meter, and a function that finds places in the picture.

    The picture has OVERSAMPLE times *size*. Its middle is *ahead* meters in front of the hip joints, and its lower edge
    *below* meters under the ground. The function takes meters, counted from the ground under the hip joints.
    """
    (wide, tall), azimuth = size, {"right": 90, "front": 180}[side]
    span, zoom = tall / scale, OVERSAMPLE * scale
    view = View("hips", azimuth, 0, (ahead, 0, span / 2 - below), span, floor=False, flat=True)
    corner = np.array([wide / 2 / scale - ahead, span - below]) * zoom
    return studio.drawing(view, size, heights), lambda points: corner + np.asarray(points) * (zoom, -zoom)


def skeleton(destination, studio):
    """The body from the right with the scanned skeleton inside, for the web page.

    Blue marks the replicas of missing bones and plate 14. The head is a replica too. It is pale, because the bones of
    the real skull are preserved. Several small replicas are pale as well.
    """
    photo, place = level_view(studio, "right", (1400, 730), 225, ahead=-0.04, below=0.4, heights=(0,))
    outlines, pen = bone_outlines(), ImageDraw.Draw(photo)
    lines = outlines["right"] + outlines["replicas"]
    bones = "body", "thigh right", "shin right", "foot right", "upper arm right", "forearm right"
    replicas = "hand right", "tail vertebrae 4 to 19", "chevrons"
    for name in bones + replicas:
        shapes = [[tuple(point) for point in place(points)] for part, points in lines if part == name]
        mask = Image.new("1", photo.size)
        for shape in shapes:  # a line inside another one runs round a gap between the bones
            area = Image.new("1", photo.size)
            ImageDraw.Draw(area).polygon(shape, fill=1)
            mask = ImageChops.logical_xor(mask, area)
        photo.paste(REPLICA if name in replicas else BONE, mask=mask)
        for shape in shapes:
            pen.line([*shape, *shape[:2]], fill=INK, width=OVERSAMPLE, joint="curve")
    trace(pen, place(dict(lines)["plate 14"]), REPLICA, 4)
    photo.reduce(OVERSAMPLE).save(destination, quality=90, method=6)


def anatomy(destination, *studios):
    """Both bodies from the right and from the front at one scale, under the outlines of the scanned skeleton."""
    scale, tall, below, outlines = 190, 560, 0.14, bone_outlines()
    sheet, draw = page((1620, 1490), "Stegosaurus stenops", "Resting pose  /  both bodies at one scale")
    for row, (name, studio) in enumerate(zip(BODIES, studios, strict=True)):
        top, size = 113 + 648 * row, proportions(studio.model)
        for left, wide, ahead, side in ((46, 1160, -0.15, "right"), (1251, 323, 0, "front")):
            photo, place = level_view(studio, side, (wide, tall), scale, ahead, below, heights=(0, 1, 2))
            pen = ImageDraw.Draw(photo)
            for part, points in outlines[side]:
                trace(pen, place(points), EVIDENCE, 2, dash=9 if part == "plate 14" else None)
            for leg in ("rh", "rf") if side == "right" else ("rh", "lh"):
                joints = [studio.data.body(f"{leg}_{part}").xpos - studio.hips for part in ("upper", "lower", "foot")]
                for x, y in place(np.array(joints)[:, [0 if side == "right" else 1, 2]]):
                    for radius, paint in ((9, PAGE), (6, INK)):
                        reach = radius * OVERSAMPLE
                        pen.ellipse((x - reach, y - reach, x + reach, y + reach), fill=paint)
            draw.text((left, top), f"{name}, from the {side}", font=font(24, "Bold"), fill=INK)
            sheet.paste(photo.reduce(OVERSAMPLE), (left, top + 36))
            for height in (1, 2):
                level = top + 36 + tall - (below + height) * scale
                draw.text((left + 8, level - 4), f"{height} m", font=font(15), fill=INK, anchor="ls")
        words = (
            f"{size['length_m']:.2f} m long. Hip joints {size['hip_height_m']:.2f} m and shoulder joints "
            f"{size['shoulder_height_m']:.2f} m above the ground, {size['shoulder_forward_m']:.2f} m apart along the "
            "body."
        )
        draw.text((46, top + 46 + tall), words, font=font(18), fill=MUTED)
    draw.line((46, 1433, 106, 1433), fill=EVIDENCE, width=3)
    for piece in strokes(np.array(((754, 1433), (814, 1433))), True, 9):
        draw.line(piece.ravel().tolist(), fill=EVIDENCE, width=3)
    draw.ellipse((1300, 1426, 1314, 1440), fill=INK)
    for left, words in (
        (120, "Scanned skeleton with its replicas, set in the pose of the present body"),
        (828, "Plate 14, which was never found, after USNM 4934"),
        (1328, "Joint centers of the model"),
    ):
        draw.text((left, 1433), words, font=font(18), fill=INK, anchor="lm")
    draw.text((46, 1463), f"Scan: {SCAN}. Plate 14: Gilmore 1914.", font=font(18), fill=MUTED, anchor="lm")
    sheet.save(destination, quality=90, method=6)


def trunk_hide(studio):
    """The triangles of the skin of head, neck, trunk and tail at rest, counted from the hip joints."""
    skin = studio.model.skin("axial_hide")
    points = studio.model.skin_vert[skin.vertadr[0] :][: skin.vertnum[0]]
    return points[studio.model.skin_face[skin.faceadr[0] :][: skin.facenum[0]]] - studio.hips


def chart(size):
    """An empty matplotlib figure of *size* pixels on the color of the page."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    pyplot.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 13.5, "text.color": INK})
    figure = pyplot.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=PAGE)

    def axes(left, top, width, height):
        place = left / size[0], 1 - (top + height) / size[1], width / size[0], height / size[1]
        plot = figure.add_axes(place, facecolor=PAGE)
        plot.grid(color="#e0e2d8", lw=1)
        plot.set_axisbelow(True)
        plot.tick_params(length=0, labelcolor=MUTED)
        for side, spine in plot.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(RULE)
        return plot

    def picture():
        figure.canvas.draw()
        image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3])
        pyplot.close(figure)
        return image

    return axes, picture


def cuts(destination, *studios):
    """The trunk hide of both bodies and the scanned skeleton, cut square to the body at the same four places."""
    from matplotlib.collections import LineCollection

    scale, step, wide, outlines = 250, 372, 1.42, bone_outlines()
    axes, picture = chart((1528, 430))
    sheet, draw = page(
        (1620, 764), "Stegosaurus stenops", "Cuts square to the body  /  seen from the front, without legs"
    )
    for column, (x, name) in enumerate(CUTS.items()):
        left = 40 + step * column
        plot = axes(left, 0, wide * scale, 1.6 * scale)
        for _, points in outlines[f"cut {x:.2f}"]:
            plot.fill(*points.T, facecolor="#c9cdbf", edgecolor="#8f968a", lw=1)
        words = []
        for body, studio, color in zip(BODIES, studios, COLORS, strict=True):
            segments = transverse_section(trunk_hide(studio), x)[..., 1:]
            plot.add_collection(LineCollection(segments, colors=color, lw=2.2, capstyle="round"))
            width, height = np.ptp(segments.reshape(-1, 2), axis=0)
            words.append(f"{body}: {width:.2f} m wide, {height:.2f} m high")
        plot.set(xlim=(-wide / 2, wide / 2), ylim=(0.5, 2.1), xticks=(-0.5, 0, 0.5), yticks=(0.5, 1, 1.5, 2))
        if column:
            plot.set_yticklabels([])
        place = f"{abs(x):.2f} m {'ahead of' if x > 0 else 'behind'} the hip joints"
        draw.text((46 + left, 113), name, font=font(20, "Bold"), fill=INK)
        draw.text((46 + left, 140), place, font=font(17), fill=MUTED)
        for line, caption in enumerate(words):
            draw.text((46 + left, 618 + 24 * line), caption, font=font(17), fill=MUTED)
    sheet.paste(picture(), (46, 176))
    left, scanned = 86, "Scanned skeleton. Its bones at the root of the tail and its left hip blade are replicas."
    for words, color in (*zip(BODIES, COLORS, strict=True), (scanned, "#c9cdbf")):
        thick = 14 if color == "#c9cdbf" else 4
        draw.line((left, 701, left + 44, 701), fill=color, width=thick)
        draw.text((left + 56, 701), words, font=font(18), fill=INK, anchor="lm")
        left += 210
    draw.text((86, 731), f"Heights and widths in meters. Scan: {SCAN}", font=font(18), fill=MUTED, anchor="lm")
    sheet.save(destination, quality=90, method=6)


def plates(destination, *studios):
    """Plates and spikes of both bodies alone, from the right and from above, each plate with its number."""
    wide, scale, middle = 1528, 266, -0.25
    sheet, draw = page((1620, 1706), "Stegosaurus stenops", "Plates and spikes without the body  /  one scale")
    for row, (name, studio) in enumerate(zip(BODIES, studios, strict=True)):
        top = 113 + 776 * row
        draw.text((46, top), f"{name}, from the right and from above", font=font(24, "Bold"), fill=INK)
        top += 36
        # Height of the picture, elevation of the camera, the point in its middle and the axis that points up in it.
        for tall, elevation, point, up in ((528, 0, (middle, 0, 1.82), 2), (190, -90, (middle, 0, 2), 1)):
            view = View("hips", 90, elevation, point, tall / scale, body=False, floor=False, flat=True)
            sheet.paste(studio.drawing(view, (wide, tall)).reduce(OVERSAMPLE), (46, top))
            for number in range(1, 20):
                points = mesh_points(studio.model, studio.data, studio.model.geom(f"plate_{number:02d}").id)
                points = points - studio.hips
                x = 46 + wide / 2 + (points[:, 0].mean() - middle) * scale
                low, high = (top + tall / 2 - (f(points[:, up]) - point[up]) * scale for f in (np.min, np.max))
                # The number stands below the foot of the plate, and seen from above on its outer side.
                y, anchor = (high - 5, "ms") if up == 1 and points[:, 1].mean() > 0 else (low + 5, "mt")
                draw.text((x, y), str(number), font=font(15), fill=INK, anchor=anchor)
            top += tall + 8
        draw.rectangle((64, top - 224, 64 + scale / 2, top - 221), fill=INK)
        draw.text((64, top - 228), "0.5 m", font=font(15), fill=INK, anchor="ls")
    words = "Seen from above, the left side of the animal is at the top. The head points to the right."
    draw.text((46, 1669), words, font=font(18), fill=MUTED)
    sheet.save(destination, quality=90, method=6)


def matched(title, views):
    """A picture of both bodies through each of the *views*, the first body on the left."""

    def picture(destination, *studios):
        rows = [(label, [studio.photograph(view) for studio in studios]) for label, view in views.items()]
        sheet = plate(f"Stegosaurus stenops   /   {title}, each pair at one scale", BODIES, rows)
        sheet.save(destination, quality=90, method=6)

    return picture


standing, details = matched("Standing", STANDING), matched("Details", DETAILS)


def gait(destination):
    """Ground force, foot clearance and balance over two strides of the walk that validation.json records."""
    samples = trial(mujoco.MjModel.from_xml_path(str(MODEL_PATH)), walking=True, seconds=60)
    walk = summarize(samples, walking=True, start=4.0)
    if not walk["lateral_sequence"] or walk["min_loaded_feet"] != 3 or walk["com_inside_loaded_hull_fraction"] < 1:
        raise RuntimeError("The words in this figure do not describe the walk")
    times, load, clearance, margin = (
        np.array([getattr(sample, name) for sample in samples]) for name in ("time", "load", "clearance", "com_margin")
    )
    strikes = {foot: touchdowns(load[:, i], clearance[:, i]) for i, foot in enumerate(FEET)}
    first, _, last = strikes["rh"][times[strikes["rh"]] >= 4][:3]
    clock = times - times[first]

    axes, picture = chart((1540, 852))
    # The left edge of each column, its values, and the limits and ticks of its height.
    columns = (174, 100 * load, (0, 80), (0, 40, 80)), (884, 100 * clearance, (0, 8.8), (0, 4, 8))
    for left, values, limits, ticks in columns:
        for row, foot in enumerate(LATERAL_SEQUENCE):
            color, i = LEGS[foot[1]][1], FEET.index(foot)
            plot = axes(left, 10 + 124 * row, 644, 100)
            plot.fill_between(clock, values[:, i], color=color, alpha=0.12, lw=0)
            plot.plot(clock, values[:, i], color=color, lw=2)
            dots = strikes[foot][(strikes[foot] >= first) & (strikes[foot] <= last)]
            plot.scatter(
                clock[dots], values[dots, i], s=62, color=color, edgecolor=PAGE, lw=1.6, zorder=3, clip_on=False
            )
            plot.set(xlim=(0, clock[last]), ylim=limits, yticks=ticks, xticks=(0, 1, 2, 3))
            if row < 3:
                plot.set_xticklabels([])
    plot = axes(174, 618, 1354, 200)
    plot.fill_between(clock, 100 * margin, color=INK, alpha=0.10, lw=0)
    plot.plot(clock, 100 * margin, color=INK, lw=2)
    plot.set(xlim=(0, clock[last]), ylim=(0, 32), yticks=(0, 10, 20, 30), xticks=(0, 1, 2, 3))

    sheet, draw = page((1620, 1128), "Stegosaurus stenops", "Scripted walk on level ground  /  two strides")
    sheet.paste(picture(), (46, 150))
    for left, top, words in (
        (220, 113, "Weight on each foot, percent of body weight"),
        (930, 113, "Lowest point of each foot, cm above the ground"),
        (220, 730, "Center of mass, cm inside the edge of the area between the feet on the ground"),
    ):
        draw.text((left, top), words, font=font(20, "Bold"), fill=INK)
    for row, foot in enumerate(LATERAL_SEQUENCE):
        middle = 210 + 124 * row
        name = f"{'Right' if foot[0] == 'r' else 'Left'} {LEGS[foot[1]][0]}"
        draw.ellipse((46, middle - 7, 60, middle + 7), fill=LEGS[foot[1]][1])
        draw.text((68, middle), name, font=font(17), fill=INK, anchor="lm")
    note = "Seconds after a touchdown of the right hind foot. The dots mark touchdowns."
    draw.text((220, 676), note, font=font(17), fill=MUTED)
    draw.line((46, 1022, 1574, 1022), fill=RULE)
    stride, period = (
        np.median([foot[name] for foot in walk["feet"].values()])
        for name in ("median_stride_length_m", "median_stride_period_s")
    )
    lines = (
        f"Whole walk, second 4 to 60: {walk['forward_speed_mps']:.3f} m/s in strides of {stride:.2f} m and "
        f"{period:.2f} s. The hind feet carry {walk['hind_load_fraction']:.0%} of the weight.",
        "The feet land in the order right hind, right fore, left hind, left fore. At least three of them carry "
        "weight at every sample. The center of mass",
        "stays above the area between the feet on the ground, at the least "
        f"{1000 * walk['com_support_margin_min_m']:.1f} mm from its edge. MuJoCo {mujoco.__version__}, 100 samples "
        "per second.",
    )
    for row, words in enumerate(lines):
        draw.text((46, 1038 + 26 * row), words, font=font(18), fill=MUTED)
    sheet.save(destination, optimize=True)


def film(destination):
    """The first ten seconds of a walk with the loaded feet below it, small enough for the web page."""
    model, options = mujoco.MjModel.from_xml_path(str(MODEL_PATH)), mujoco.MjvOption()
    options.geomgroup[3], options.sitegroup[:] = 0, 0
    with TemporaryDirectory() as directory:
        walk = Path(directory) / "walk.mp4"
        render_walk(walk, model, options)
        encode(walk, destination, "-an", "-vf", "scale=960:600:flags=lanczos", *H264)


def poster(source, destination):
    encode(source, destination, "-frames:v", "1", "-vf", "scale=800:500:flags=lanczos", start=POSTER_S)


def encode(source, destination, *settings, start=0.0):
    command = ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-i", str(source), *settings, str(destination)]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help=f"{', '.join(PARTS)}; all of them when omitted")
    add_site_option(parser)
    args = parser.parse_args()
    parts = set(args.parts) or set(PARTS)
    if unknown := parts - set(PARTS):
        parser.error(f"unknown part(s): {', '.join(sorted(unknown))}")
    static = site_checkout(args.site) / "static" if parts & {"film", "skeleton"} else None
    if "film" in parts:
        publish(film, static / f"videos/{FILM}.mp4")
        publish(lambda image: poster(static / f"videos/{FILM}.mp4", image), static / f"img/posters/{FILM}.jpg")
    if "skeleton" in parts:
        studio = Studio(MODEL_PATH)
        publish(skeleton, static / "img/animals/stegosaurus_stenops-detail.webp", studio)
        studio.close()
    if "gait" in parts:
        publish(gait, Path(__file__).with_name("gait.png"))
    figures = {
        "anatomy": (anatomy, FIGURES / "anatomy.webp"),
        "cuts": (cuts, FIGURES / "cuts.webp"),
        "plates": (plates, FIGURES / "plates.webp"),
        "standing": (standing, FIGURES / "matched_standing.webp"),
        "details": (details, FIGURES / "matched_details.webp"),
    }
    if wanted := [figures[part] for part in PARTS if part in parts & figures.keys()]:
        with TemporaryDirectory() as directory:
            studios = [Studio(path) for path in (first_model(directory), MODEL_PATH)]
        for picture, destination in wanted:
            publish(picture, destination, *studios)
        for studio in studios:
            studio.close()


if __name__ == "__main__":
    main()
