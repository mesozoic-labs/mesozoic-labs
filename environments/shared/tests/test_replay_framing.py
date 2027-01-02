"""Check the 640 x 480 replay frustum without an OpenGL context or video encoder."""

from itertools import product

import mujoco
import numpy as np
import pytest

from environments.shared.evaluation import stance_camera_views
from environments.shared.species_names import curriculum_model_ids
from environments.shared.species_registry import env_class


def _animal_points(model, data, scene):
    """Deformed skin vertices and the oriented bounds of visible rigid geoms, including robots."""
    parts = []
    if model.nskinvert:
        parts.append(scene.skinvert.reshape(-1, 3)[: model.nskinvert])
    signs = np.array(list(product((-1, 1), repeat=3)))
    for geom in scene.geoms[: scene.ngeom]:
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
            i = geom.objid
            bounds = model.geom_aabb[i]
            corners = bounds[:3] + signs * bounds[3:]
            parts.append(data.geom_xpos[i] + corners @ data.geom_xmat[i].reshape(3, 3).T)
    return np.vstack(parts)


@pytest.mark.parametrize("model_id", curriculum_model_ids(), ids=str)
def test_replay_framing(model_id):
    with env_class(model_id)(reset_noise_scale=0.0) as env:
        env.reset(seed=42)
        model, data = env.model, env.data
        scene = mujoco.MjvScene(model, maxgeom=1000)
        # Use the renderer's visibility defaults but exclude the static floor.
        mujoco.mjv_updateScene(
            model, data, mujoco.MjvOption(), None, env._make_camera(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene
        )
        points = _animal_points(model, data, scene)
        for view, preset in {"default": {}, **stance_camera_views(model_id)}.items():
            camera = env._make_camera()
            for attr, value in preset.items():
                setattr(camera, attr, value)
            # Turning relative to the tracking camera is equivalent to orbiting the
            # same pose. Only the default (also used by the dashboard) films turns.
            start = camera.azimuth
            headings = range(0, 360, 15) if view == "default" else (0,)
            for yaw in headings:
                camera.azimuth = start - yaw
                mujoco.mjv_updateCamera(model, data, camera, scene)
                eye = mujoco.mjv_averageCamera(*scene.camera)
                relative = points - eye.pos
                depth = relative @ eye.forward
                assert depth.min() > eye.frustum_near and depth.max() < eye.frustum_far
                half_height = depth * eye.frustum_top / eye.frustum_near
                right = np.cross(eye.forward, eye.up)
                x = (relative @ right) / half_height * (480 / 640)
                y = (relative @ eye.up) / half_height
                # Require at least 2% of the image on each edge.
                margin = (1 - max(abs(x).max(), abs(y).max())) / 2
                assert margin >= 0.02, f"{view}, {yaw}° turn: nearest edge margin {margin:.1%}"
                if yaw == 0:
                    # A distant camera can pass the edge check but obscure stance details.
                    assert max(np.ptp(x), np.ptp(y)) / 2 >= 0.25, f"{view} too small"
