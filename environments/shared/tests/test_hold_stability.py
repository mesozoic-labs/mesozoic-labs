"""Geometry and phase checks for offline Hold comparisons."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.gait.hold_stability import HoldScale, loaded_travel
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.model_id import ModelId
from environments.shared.species_registry import env_class

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")


def make_env(model_id):
    return env_class(model_id)(**load_stage_config(model_id, "hold")["env_kwargs"])


@pytest.mark.parametrize(
    ("species", "width", "pad"),
    [
        ("tyrannosaurus_rex", 0.1832, 0.084),
        ("velociraptor_mongoliensis", 0.131, None),  # no sole pad
        ("compsognathus_longipes", 0.074, 0.018),
        ("allosaurus_fragilis", 0.38, 0.164),
        ("dibothrosuchus_elaphros", 0.095, None),  # unequal fore and hind pads, 90 and 100 mm wide stances
        ("brachiosaurus_altithorax", 0.60, None),
        ("triceratops_horridus", 0.9018, None),
    ],
)
def test_home_references_are_model_specific_and_leave_live_pose_alone(species, width, pad):
    model_id = ModelId(species, "anatomical")
    with make_env(model_id) as env:
        env.reset(seed=3042)
        qpos = env.data.qpos.copy()
        scale = HoldScale.from_env(env, model_id)
        np.testing.assert_array_equal(env.data.qpos, qpos)
        assert scale.stance_width_m == pytest.approx(width, abs=1e-5)
        assert scale.sole_length_m == pad
        if model_id == TYRANNOSAURUS_REX:
            assert scale.home_height_m == pytest.approx(0.624825)
            assert scale.body_weight_n == pytest.approx(839.448)
            with pytest.raises(ValueError, match="does not match"):
                HoldScale.from_env(env, ModelId("velociraptor_mongoliensis", "anatomical"))


def test_dimensionless_ratios_use_consistent_references():
    scale = HoldScale(stance_width_m=0.2, home_height_m=0.5, body_weight_n=800, sole_length_m=0.08)
    ratios = scale.normalize(slip_m=0.002, drift_m=0.005, work_j=8)
    assert ratios == pytest.approx(
        {"slip_pct_stance": 1, "slip_pct_sole": 2.5, "drift_pct_height": 1, "work_pct_body_weight_height": 2}
    )
    assert HoldScale(0.4, 1, 1600, 0.16).normalize(slip_m=0.004, drift_m=0.01, work_j=32) == ratios
    assert HoldScale(0.2, 0.5, 800).normalize(slip_m=0, drift_m=0, work_j=0)["slip_pct_sole"] is None


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), True])
def test_bad_measurements_cannot_rank_as_zero(bad):
    with pytest.raises(ValueError, match="home_height_m"):
        HoldScale(0.2, bad, 800)
    with pytest.raises(ValueError, match="work_j"):
        HoldScale(0.2, 0.5, 800).normalize(slip_m=0, drift_m=0, work_j=bad)
    with pytest.raises(ValueError, match="positive"):
        HoldScale(0.2, 0.5, 800, 0)


def trace_for(speeds):
    speed = np.asarray(speeds, dtype=float)
    return SimpleNamespace(
        dt=0.02,
        length=len(speed),
        frame_skip=speed.shape[1],
        n_feet=speed.shape[2],
        leg_slip_speed=speed,
        leg_down_frac=np.isfinite(speed).mean(axis=1),
        terminated=False,
    )


def test_cross_foot_maximum_is_taken_after_time_integration():
    trace = trace_for(
        [
            [[4, np.nan], [4, 1]],
            [[0, 2], [0, 3]],
            [[1, 1], [1, 0]],
        ]
    )
    # Right wins settling and the whole episode. Left wins the Hold phase.
    assert loaded_travel(trace, settle_steps=1) == pytest.approx(
        {
            "settle_loaded_slip_m": 0.08,
            "hold_loaded_slip_m": 0.06,
            "late_loaded_slip_m": 0.02,
            "total_loaded_slip_m": 0.10,
        }
    )


def test_travel_rejects_unobserved_windows_and_inconsistent_samples():
    trace = trace_for(np.zeros((4, 2, 2)))
    assert loaded_travel(trace, settle_steps=1)["late_loaded_slip_m"] == 0
    for invalid in (0, 3, 4):
        with pytest.raises(ValueError, match="complete episode"):
            loaded_travel(trace, settle_steps=invalid)
    trace.leg_slip_speed[-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="loaded fraction"):
        loaded_travel(trace, settle_steps=1)
    trace.leg_slip_speed[-1, :, 0] = np.nan
    with pytest.raises(ValueError, match="no loaded samples"):
        loaded_travel(trace_for(trace.leg_slip_speed), settle_steps=1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("terminated", True),
        ("leg_slip_speed", None),
        ("leg_slip_speed", np.ones((4, 2, 1))),
        ("leg_slip_speed", np.full((4, 2, 2), -1.0)),
        ("leg_slip_speed", np.full((4, 2, 2), np.inf)),
        ("dt", 0),
    ],
)
def test_incomplete_trace_or_invalid_recording(field, value):
    trace = trace_for(np.zeros((4, 2, 2)))
    setattr(trace, field, value)
    with pytest.raises(ValueError):
        loaded_travel(trace, settle_steps=1)


def test_recorded_slip_matches_contact_integration():
    with make_env(TYRANNOSAURUS_REX) as env:
        env.reset(seed=3077)
        with SubstepContactRecorder(env, Morphology.from_env(env, TYRANNOSAURUS_REX)).record_slip() as recorder:
            action = np.zeros(env.action_space.shape)
            for _ in range(50):
                _, reward, terminated, truncated, _ = env.step(action)
                assert not (terminated or truncated)
                recorder.end_step(action, reward)
            trace = recorder.end_episode()
        measured = loaded_travel(trace, settle_steps=20)
        expected = np.nansum(trace.leg_slip_speed[20:], axis=(0, 1)).max() * env.model.opt.timestep
        assert expected > 0
        assert measured["hold_loaded_slip_m"] == pytest.approx(expected)
