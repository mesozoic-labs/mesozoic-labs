"""Draw the present Stegosaurus beside its previous body, both standing in their neutral pose.

Run python -m examples.stegosaurus_stenops.render_review from the repository root. It draws two sheets, with the previous
body on the left and the present one on the right:

    matched_standing  the whole body from six sides, each pair at one scale, with the hip joints at the same place
    matched_details   head, shoulder and hips, the highest plate from the front, tail spikes, and feet, also from below

The files of the previous body come from commit BASE. A shallow clone has to fetch that commit first.
"""

import argparse
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import mujoco
import numpy as np
from PIL import Image

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import HEIGHT, WIDTH, plate

from .build import MODEL_PATH

BASE = "e9f6c797cba41cb1cccbde177730f249fdc9c643"  # the last revision of the first body
BODIES = "Previous body", "Present body"
FIGURES = REPOSITORY_ROOT / "docs/reviews/stegosaurus_stenops_2026_12"
SKY, FLOOR = (222, 229, 227), (0.90, 0.92, 0.94)
# The shadow map is centered on the axis of the light, which here passes through the middle of the animal. The map
# reaches SHADOW_REACH meters to each side of it. An edge of the map within the picture leaves dotted marks on the floor.
MIDDLE, SHADOW_REACH = (-0.75, 0.0, 1.0), 25.0


class View(NamedTuple):
    """A camera far away, whose picture spans *span* meters from bottom to top around a target near a landmark."""

    landmark: str
    azimuth: float
    elevation: float
    offset: tuple[float, float, float]
    span: float
    only: str | None = None  # the one plate that is drawn
    floor: bool = True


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
    "Highest plate from the front": View("plate_apex", 180, 0, (0, 0.06, -0.33), 0.85, only="plate_13"),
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
        view = model.vis.global_
        view.offwidth, view.offheight, view.fovy = 2 * WIDTH, 2 * HEIGHT, 6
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
        self.renderer = mujoco.Renderer(model, 2 * HEIGHT, 2 * WIDTH)

    def place(self, landmark):
        if landmark == "hips":
            return self.data.body("lh_upper").xpos * (1, 0, 0)
        names = [self.model.site(i).name for i in range(self.model.nsite)]
        return (self.data.site if landmark in names else self.data.body)(landmark).xpos

    def render(self, view, shadows=False, ids=False):
        camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
        camera.azimuth, camera.elevation = view.azimuth, view.elevation
        camera.lookat[:] = self.place(view.landmark) + view.offset
        camera.distance = view.span / 2 / np.tan(np.deg2rad(3))
        options.geomgroup[0], options.geomgroup[3] = view.floor, 0
        options.sitegroup[:] = 0
        if ids:
            self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera, options)
        for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
            self.renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
        picture = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        return picture

    def photograph(self, view):
        """The animal under even light. It casts its shadow on the floor alone, which keeps its shape readable."""
        self.model.geom_group[:] = self.groups
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            if view.only and name.startswith("plate_") and name != view.only:
                self.model.geom_group[i] = 3
        ids = self.render(view, ids=True)
        floor = (ids[..., 0] == self.model.geom("ground").id) & (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        picture = np.where(floor[..., None], self.render(view, shadows=True), self.render(view))
        return Image.fromarray(picture).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def previous_model(directory):
    """Write the example of commit BASE into *directory* and return the path of its model."""
    example = MODEL_PATH.parent.relative_to(REPOSITORY_ROOT)
    archive = directory / "base.tar"
    subprocess.run(["git", "-C", str(REPOSITORY_ROOT), "archive", "-o", str(archive), BASE, str(example)], check=True)
    with tarfile.open(archive) as files:
        files.extractall(directory, filter="data")
    return directory / example / MODEL_PATH.name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=FIGURES, help="folder for the sheets (default: %(default)s)")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        studios = [Studio(path) for path in (previous_model(Path(directory)), MODEL_PATH)]
        for name, views in (("standing", STANDING), ("details", DETAILS)):
            rows = [(label, [studio.photograph(view) for studio in studios]) for label, view in views.items()]
            sheet = plate(f"Stegosaurus stenops   /   {name.capitalize()}, each pair at one scale", BODIES, rows)
            sheet.save(output / f"matched_{name}.webp", quality=90, method=6)
        for studio in studios:
            studio.renderer.close()


if __name__ == "__main__":
    main()
