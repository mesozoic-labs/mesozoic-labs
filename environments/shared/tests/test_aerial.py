"""Exercise the four shared objectives against the measured Quetzalcoatlus glide."""

import gymnasium as gym
import numpy as np
import pytest

from environments.quetzalcoatlus_northropi.anatomical.audit import level_wings
from environments.shared.motion.aerial import BEHAVIORS, AerialEnv, Task
from environments.shared.motion.flight_evaluation import evaluate, scenarios

SPECIES = "quetzalcoatlus_northropi"
FIXED = np.zeros(2, dtype=np.float32)


@pytest.mark.parametrize(
    ("behavior", "parent", "trials"),
    [("hold", None, 3), ("recover", "hold", 6), ("locomote", "recover", 3), ("follow_direction", "locomote", 6)],
)
def test_common_interface_and_seeded_training(behavior, parent, trials):
    task = Task(SPECIES, behavior)
    assert task.parent == parent and len(scenarios(task)) == trials
    with AerialEnv(task) as env:
        assert env.action_space.contains(FIXED)
        with pytest.raises(gym.error.ResetNeeded):
            env.step(FIXED)
        first, _ = env.reset(seed=21)
        command = env.command
        assert first.shape == (21,) and env.observation_space.contains(first)
        env.step(FIXED)
        repeated, _ = env.reset(seed=21)
        np.testing.assert_array_equal(repeated, first)
        assert command == env.command
        samples = set()
        for seed in range(16):
            env.reset(seed=seed)
            samples.add(env.command)
        assert len(samples) > 2
        if behavior == "recover":
            assert {c.pulse_nm for c in samples} == {-250, 0, 250}
            assert all(c.bank_deg == 0 if c.pulse_nm else 2.5 <= abs(c.bank_deg) <= 5 for c in samples)
        else:
            assert all(abs(c.bank_deg) <= 1 and not c.pulse_nm for c in samples)
        assert all(23.5 <= c.speed_m_s <= 24.5 and abs(c.course_deg) <= 2 for c in samples)
        assert any(c.speed_m_s != 24 for c in samples) == (behavior in ("locomote", "follow_direction"))
        assert any(c.course_deg != 0 for c in samples) == (behavior == "follow_direction")


def test_reject_other_species_and_unmodelled_tasks():
    with pytest.raises(ValueError, match="species"):
        Task("tyrannosaurus_rex", "hold")
    with pytest.raises(ValueError, match="behavior"):
        Task(SPECIES, "launch")


@pytest.mark.parametrize(
    ("behavior", "options"),
    [
        ("hold", {"wind": 2}),
        ("hold", {"bank_deg": 2}),
        ("hold", {"pulse_nm": 1}),
        ("recover", {"speed_m_s": 24.1}),
        ("recover", {"pulse_nm": -251}),
        ("locomote", {"course_deg": 1}),
        ("locomote", {"speed_m_s": np.nan}),
        ("follow_direction", {"course_deg": 2.1}),
        ("follow_direction", {"speed_m_s": 25}),
    ],
)
def test_reject_out_of_range_scenarios(behavior, options):
    with AerialEnv(Task(SPECIES, behavior)) as env:
        with pytest.raises(ValueError):
            env.reset(options=options)


def test_hold_reproduces_fixed_glide_and_charges_for_lost_speed():
    with AerialEnv(Task(SPECIES, "hold")) as env:
        env.reset(options={"bank_deg": 0})
        for bad in ([1], [0, np.nan], [1.1, 0]):
            with pytest.raises(ValueError, match="pitch"):
                env.step(bad)
        for step in range(80):
            obs, reward, terminated, truncated, info = env.step(FIXED)
            assert env.observation_space.contains(obs) and 0 < reward <= 1
            assert not terminated and truncated == (step == 79)
        assert info["along_m"] == pytest.approx(95.1495, abs=1e-3)
        assert info["drop_m"] == pytest.approx(6.3918, abs=1e-3)
        assert abs(info["across_m"]) < 1e-5
        assert info["energy_loss_m"] == pytest.approx(6.9873, abs=1e-3)
        with pytest.raises(gym.error.ResetNeeded):
            env.step(FIXED)


@pytest.mark.parametrize("sign", (-1, 1))
def test_pulse_is_two_decisions_with_no_residual_load(sign):
    with AerialEnv(Task(SPECIES, "recover")) as env:
        env.reset(options={"pulse_nm": sign * 250})
        for step in range(80):
            *_, info = env.step(FIXED)
            assert info["pulse_nm"] == (sign * 250 if 20 <= step < 22 else 0)
            assert env.data.body("torso").xfrc_applied[3] == 0
        # Same response as the published roll disturbance, mirrored for negative torque.
        assert info["heading_deg"] == pytest.approx(sign * 1.6203, abs=1e-3)
        env.reset(options={"bank_deg": 0})
        assert env.command.pulse_nm == 0


def test_level_wings_can_hide_large_sideslip():
    panel = evaluate(Task(SPECIES, "recover"), level_wings)
    trial = next(row for row in panel["episodes"] if row["start_bank_deg"] == 5)
    assert trial["completed"] and trial["last_second_peak_bank_deg"] < 0.15
    assert abs(trial["end_course_deg"]) < 0.3 and trial["max_cross_track_m"] < 0.22
    assert trial["end_heading_deg"] == pytest.approx(-23.22, abs=0.01)
    assert trial["peak_sideslip_deg"] > 20 and trial["settled_since_s"] is None


def test_commands_change_the_observation_and_score_without_changing_initial_physics():
    with AerialEnv(Task(SPECIES, "follow_direction")) as env:
        left, _ = env.reset(options={"speed_m_s": 23.5, "course_deg": 2})
        right, _ = env.reset(options={"speed_m_s": 24.5, "course_deg": -2})
        np.testing.assert_array_equal(left[:-3], right[:-3])
        np.testing.assert_allclose(left[-3:], [0.5, -1.7, -np.radians(2)])
        np.testing.assert_allclose(right[-3:], [-0.5, -1.7, np.radians(2)])

    panel = evaluate(Task(SPECIES, "follow_direction"), lambda _: np.array([-0.01, 0.01]))
    rows = {row["name"]: row for row in panel["episodes"]}
    assert rows["reference_left"]["end_course_deg"] > 0
    assert rows["reference_left"]["end_heading_deg"] < 0
    assert rows["reference_left"]["return"] > rows["reference_right"]["return"]
    assert rows["reference_left"]["max_cross_track_m"] < rows["reference_right"]["max_cross_track_m"]
    assert panel["summary"]["settled"] == 0


def test_cruise_requires_a_speed_response():
    panel = evaluate(Task(SPECIES, "locomote"), lambda _: FIXED)
    slow, reference, fast = panel["episodes"]
    assert [row["speed_command_m_s"] for row in panel["episodes"]] == [23.5, 24, 24.5]
    assert reference["return"] > slow["return"] > fast["return"]
    assert panel["summary"]["completed"] == 3 and panel["summary"]["settled"] == 0


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_failed_flights_remain_in_the_report(behavior):
    report = evaluate(Task(SPECIES, behavior), lambda _: np.array([1.0, -1.0]))
    assert report["summary"]["completed"] == report["summary"]["settled"] == 0
    assert all(row["time_s"] < 4 and row["failure"] == "tilt" for row in report["episodes"])
