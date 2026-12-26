"""Draw the still pictures of the small octopus for its web page, its README and the review of its proportions.

Run python -m examples.keuppia_levante.render_review from the repository root, with the test and viz extras. Name the
parts to draw only some of them:

detail      the close-up of head, arms and suckers for the web page, into the website checkout named by --site
comparison  the previous and the revised body side by side, into docs/media
anatomy     both bodies at one scale under the outline of the evidence, into docs/reviews
views       both bodies from six fixed places, into docs/reviews

The previous body comes from the history of this repository, so a shallow clone has to fetch that commit first.
render.py makes the replay of the arm, and tools.render_turntables the rotating views and the card.
"""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import add_site_option, keep_ramps, site_checkout

# Both octopuses share one design of their pages.
from examples.nanaimoteuthis_haggarti.render_review import (
    ACCENT,
    EVIDENCE,
    INK,
    MUTED,
    OVERSAMPLE,
    PAGE,
    PLATE,
    font,
    page,
    publish,
    strokes,
)
from tools.render_turntables import set_background, studio

from .build import MODEL_PATH
from .proportions import BODY_SECTIONS, EYE_CENTER

# The last revision of the body as wide as the flattened fossil, for the comparisons.
BASE = "e9f6c797cba41cb1cccbde177730f249fdc9c643"
MEDIA = REPOSITORY_ROOT / "docs/media"
FIGURES = REPOSITORY_ROOT / "docs/reviews/keuppia_levante_2026_12"
PARTS = ("detail", "comparison", "anatomy", "views")

#: Azimuth, elevation, distance, look-at point and field of view, all in meters and degrees. The animal faces +x and
#: rests on the plane z = 0.
CLOSE_UP = (100, 24, 0.11, (-0.008, -0.022, 0.015), 38)
WHOLE = (113, -32, 0.76, (0, 0, 0.01), 19)
HEAD = (132, -22, 0.24, (-0.020, 0, 0.022), 19)
CROWN = (90, 60, 0.42, (-0.02, 0, 0.005), 19)
VIEWS = {
    "From above": (90, -89.9, 1.12, (0.01, 0.008, 0.01), 19),
    "From the left": (270, -4, 0.50, (-0.035, 0, 0.02), 19),
    "From the front": (180, -10, 0.36, (0, 0, 0.02), 19),
    "Whole animal": WHOLE,
    "Head and eye": HEAD,
    "Arm crown from below": CROWN,
}


class Tabletop:
    """One resting animal without its deck, under the lamps of the website's turntable."""

    def __init__(self, path):
        spec = mujoco.MjSpec.from_file(str(path))
        # The tabletop has no sky, and the background of a picture is one.
        flat = {"type": mujoco.mjtTexture.mjTEXTURE_SKYBOX, "builtin": mujoco.mjtBuiltin.mjBUILTIN_FLAT}
        spec.add_texture(name="studio_sky", width=4, height=24, **flat)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.options = studio(self.model)
        set_background(self.model, PLATE)
        self.model.vis.map.znear = 0.002  # Some cameras stand between the arms.

    def photograph(self, size, azimuth, elevation, distance, lookat, fovy, orthographic=False):
        """Return the picture at OVERSAMPLE times *size*. The orthographic camera takes *fovy* in meters."""
        width, height = OVERSAMPLE * size[0], OVERSAMPLE * size[1]
        view = self.model.vis.global_
        view.offwidth, view.offheight, view.fovy, view.orthographic = width, height, fovy, orthographic
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = lookat
        with mujoco.Renderer(self.model, width=width, height=height) as renderer:
            keep_ramps(renderer)
            renderer.update_scene(self.data, camera=camera, scene_option=self.options)
            for flag in ("mjRND_FOG", "mjRND_HAZE", "mjRND_REFLECTION", "mjRND_SHADOW"):
                renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
            return Image.fromarray(renderer.render())

    def points(self, name):
        """Millimeters from the middle of the arm crown to the points of a skin. All skins are drawn at rest."""
        skin = self.model.skin(name)
        points = self.model.skin_vert[skin.vertadr[0] :][: skin.vertnum[0]]
        return 1000 * (points - self.data.body("arm_crown").xpos)


def restore_previous(directory):
    """Write the model file of BASE and return its path."""
    source = MODEL_PATH.relative_to(REPOSITORY_ROOT).as_posix()
    path = Path(directory) / "model.xml"
    path.write_bytes(subprocess.check_output(["git", "-C", str(REPOSITORY_ROOT), "show", f"{BASE}:{source}"]))
    return path


def detail(destination, revised):
    revised.photograph((1400, 730), *CLOSE_UP).reduce(OVERSAMPLE).save(destination, quality=90, method=6)


def pairs(destination, previous, revised, rows, **options):
    """Both bodies through the same cameras, one row for each."""
    sheet = Image.new("RGB", (1464, 152 + 374 * len(rows)), PAGE)
    draw = ImageDraw.Draw(sheet)
    draw.text((36, 14), "Keuppia levante", font=font(47, "Italic", "LiberationSerif"), fill=INK)
    draw.text((1428, 57), "31.6 cm  ·  Tabletop model", font=font(21, "Bold"), fill=ACCENT, anchor="rs")
    for column, (name, body) in enumerate((("Previous model", previous), ("Revised model", revised))):
        left = 36 + 706 * column
        draw.text((left, 76), name, font=font(25, "Bold"), fill=INK)
        for row, (label, view) in enumerate(rows.items()):
            top = 118 + 374 * row
            sheet.paste(body.photograph((686, 358), *view).reduce(OVERSAMPLE), (left, top))
            if not column:
                width = draw.textlength(label, font=font(15, "Bold"))
                draw.rectangle((left + 9, top + 9, left + 25 + width, top + 34), fill=PAGE)
                draw.text((left + 17, top + 13), label, font=font(15, "Bold"), fill=ACCENT)
    notes = "MuJoCo · Resting pose · Camera and lighting matched within each row"
    note = f"{notes} · Previous model at commit {BASE[:8]}"
    draw.text((36, sheet.height - 28), note, font=font(18), fill=MUTED)
    sheet.save(destination, **options)


def comparison(destination, previous, revised):
    rows = {"Whole animal": WHOLE, "Head and eye": HEAD, "Arm crown from below": CROWN}
    pairs(destination, previous, revised, rows, quality=90, method=6)


def views(destination, previous, revised):
    pairs(destination, previous, revised, VIEWS, optimize=True)


def outlines():
    """The living mantle and head by the evidence, from the rear end to the eyes: seen from the side and from above.

    In front of the eyes the drawn head bends down to the arms, for which the fossil gives no outline.
    """
    x, half_width, low, high = np.array([row for row in BODY_SECTIONS if row[0] <= EYE_CENTER[0]], dtype=float).T
    place = x[0] + (x[-1] - x[0]) * np.linspace(0, 1, 200) ** 2  # Close together at the round rear end.
    wide, tall = (np.sqrt(PchipInterpolator(x, half**2)(place)) for half in (half_width, (high - low) / 2))
    middle = np.interp(place, x, (low + high) / 2)
    edges = (middle + tall, middle - tall), (wide, -wide)
    return [np.column_stack([np.r_[place[::-1], place], np.r_[one[::-1], other]]) for one, other in edges]


def anatomy(destination, previous, revised):
    """Both bodies from the side and from above, at 5 pixels to the millimeter, under one outline."""
    scale, width, left_end = 5, 840, -133
    zoom = scale * OVERSAMPLE
    sheet, draw = page((1800, 1120), "Keuppia levante", "Tabletop model  /  MuJoCo resting pose")
    # Name of the view, elevation of the camera, axis that points up in it, its highest place, height and top.
    rows = (("from the side", 0, 2, 45, 320, 112), ("from above", -90, 1, 48, 480, 512))
    turn = np.linspace(0, 2 * np.pi, 361)
    for column, (name, body) in enumerate((("Previous", previous), ("Revised", revised))):
        left = 46 + 868 * column
        skin, iris = body.points("mantle_head_and_crown_mantle"), body.points("irises_iris")
        eyes, rear = iris[:, 0].mean(), skin[:, 0].min()
        mantle = skin[skin[:, 0] < eyes - 25]
        ellipsoid = body.model.geom("mantle")
        captions = (
            f"{eyes - rear:.0f} mm from the rear end to the eyes. {np.ptp(mantle[:, 2]):.0f} mm high.",
            f"{np.ptp(mantle[:, 1]):.0f} mm wide.",
        )
        for (view, elevation, up, highest, height, top), outline, caption in zip(
            rows, outlines(), captions, strict=True
        ):
            middle = np.zeros(3)
            middle[[0, up]] = left_end + width / scale / 2, highest - height / scale / 2
            lookat = (middle / 1000 + body.data.body("arm_crown").xpos).tolist()
            photo = body.photograph((width, height), 90, elevation, 1, lookat, height / scale / 1000, orthographic=True)
            pen = ImageDraw.Draw(photo)
            center, halves = 1000 * ellipsoid.pos[[0, up]], 1000 * ellipsoid.size[[0, up]]
            oval = center + halves * np.column_stack([np.cos(turn), np.sin(turn)])
            pieces = []
            for line, broken in ((outline, False), (oval, True)):
                pixels = np.column_stack([line[:, 0] - left_end, highest - line[:, 1]]) * zoom
                pieces += strokes(pixels, broken, 2.4 * zoom)
            # A pale edge keeps the lines visible on the dark skin.
            for color, thickness in ((PAGE, 4), (EVIDENCE, 2)):
                for piece in pieces:
                    pen.line(piece.ravel().tolist(), fill=color, width=thickness * OVERSAMPLE, joint="curve")
            draw.text((left, top), f"{name} body, {view}", font=font(24, "Bold"), fill=INK)
            sheet.paste(photo.reduce(OVERSAMPLE), (left, top + 36))
            draw.text((left, top + 46 + height), caption, font=font(18), fill=MUTED)
            bottom = top + 36 + height
            draw.rectangle((left + 18, bottom - 20, left + 18 + 20 * scale, bottom - 17), fill=INK)
            draw.text((left + 18, bottom - 40), "2 cm", font=font(15, "Bold"), fill=INK)
    legend = ((46, "Living mantle and head by the evidence", False), (520, "Ellipsoid of the simulated body", True))
    for start, words, broken in legend:
        for piece in strokes(np.array([(start, 1077), (start + 60, 1077)], dtype=float), broken, 13):
            draw.line(piece.ravel().tolist(), fill=EVIDENCE, width=3)
        draw.text((start + 76, 1066), words, font=font(18), fill=INK)
    sheet.save(destination, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help=f"{', '.join(PARTS)}; all of them when omitted")
    add_site_option(parser)
    args = parser.parse_args()
    parts = set(args.parts) or set(PARTS)
    if unknown := parts - set(PARTS):
        parser.error(f"unknown part(s): {', '.join(sorted(unknown))}")
    site = site_checkout(args.site) if "detail" in parts else None
    revised = Tabletop(MODEL_PATH)
    if site:
        publish(detail, site / "static/img/animals/keuppia_levante-detail.webp", revised, stage=site)
    figures = {
        "comparison": (comparison, MEDIA / "keuppia_levante-comparison.webp"),
        "anatomy": (anatomy, FIGURES / "anatomy.png"),
        "views": (views, FIGURES / "views.png"),
    }
    if wanted := [figures[part] for part in PARTS if part in parts & figures.keys()]:
        with TemporaryDirectory() as history:
            previous = Tabletop(restore_previous(history))
        for picture, destination in wanted:
            publish(picture, destination, previous, revised)


if __name__ == "__main__":
    main()
