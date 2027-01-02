"""Keep the published tabletop model and its record in sync and exercise its three-tendon transmission."""

import json

import mujoco
import numpy as np
import pytest

from environments.keuppia_levante.anatomical.build import ARM_LENGTH, MODEL_PATH, write_model
from environments.keuppia_levante.anatomical.validate import run_trial


def test_tabletop_model_matches_builder_and_specimen_dimensions(tmp_path):
    generated = tmp_path / "model.xml"
    write_model(generated)
    assert generated.read_bytes() == MODEL_PATH.read_bytes()
    model = mujoco.MjModel.from_xml_path(str(generated))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # The published mantle of 112 x 63 mm ends between the eyes and is as wide as the flattened fossil. The ellipsoid
    # stands for the mantle and the head, 128 mm from the rear end to the mouth. It is as wide as the living body is
    # estimated to have been, 50 mm.
    np.testing.assert_allclose(2 * model.geom("mantle").size[:2], [0.128, 0.050])
    # Stretched out, the animal measures 316 mm (test_keuppia_proportions.py). Here its head bends down to the mouth and
    # the straight arm starts from its place on the ring, so the two ends lie closer together.
    np.testing.assert_allclose(data.site("arm0_tip").xpos[0] - data.site("mantle_rear").xpos[0], 0.29893431)
    for arm in range(8):
        chain = [data.body(f"arm{arm}_{i}").xpos.copy() for i in range(10)]
        chain.append(data.site(f"arm{arm}_tip").xpos.copy())
        arc_length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
        np.testing.assert_allclose(arc_length, ARM_LENGTH, atol=1e-6)
    assert model.nu == model.ntendon == 3
    assert np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON)
    assert np.all(model.actuator_gear[:, 0] == -1)
    assert np.all(model.actuator_ctrlrange[:, 0] == 0)


def test_scripted_pull_and_return():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    report = run_trial(model)
    assert report["passed"], report
    # validation.json is the record of this run, and the README quotes it. A nanometer allows for rounding on another
    # processor: noise of 1e-9 in the masses and the stiffness moves the numbers by less than a tenth of that.
    record = json.loads(MODEL_PATH.with_name("validation.json").read_text(encoding="utf-8"))
    assert report == {name: pytest.approx(value, abs=1e-9) for name, value in record.items()}
