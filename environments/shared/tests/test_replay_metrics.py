"""Dashboard measurements follow this episode's frames and executed commands."""

import math

import pytest

from environments.shared.replay_metrics import dashboard_rows


def test_hold_uses_reset_origin_and_distinguishes_missing_force_from_zero():
    stance = [
        dict(step=1, root_x=2.03, root_y=-1.04, root_clearance=0.4, root_z=3, root_pitch_deg=-5, root_euler_roll_deg=2),
        dict(step=2, fl_floor_down=0, fl_floor_force_n=0, rl_floor_down=1, rl_floor_force_n=3.5, terminated=1),
    ]
    first, last = dashboard_rows("hold", stance, 0.02, origin=(2, -1))
    assert first.keys() == last.keys()
    assert (first["frame_index"], first["step"], first["time_s"]) == (0, 1, 0.02)
    assert (first["drift_x_m"], first["drift_y_m"], first["drift_m"]) == pytest.approx((0.03, -0.04, 0.05))
    assert (first["root_clearance"], first["root_pitch_deg"], first["root_euler_roll_deg"]) == (0.4, -5, 2)
    assert first["fl_floor_down"] is first["fl_floor_force_n"] is None
    assert last["fl_floor_down"] == last["fl_floor_force_n"] == 0
    assert last["rl_floor_down"] == 1 and last["rl_floor_force_n"] == 3.5
    assert last["terminated"] is True and last["drift_m"] is None
    assert "desired_speed" not in first


def test_follow_uses_executed_event_at_post_step_time_and_masks_inactive_heading():
    movement = dict(
        command_event_id=0,
        command_event_start_s=0,
        desired_speed=2.1,
        actual_speed=1.4,
        desired_heading=math.radians(-179),
        actual_heading=math.radians(178),
        tracking_dwell_s=0.01,
    )
    stop = dict(movement, command_event_id=1, command_event_start_s=0.01, desired_speed=0, heading_active=0)
    turn, brake, waiting = dashboard_rows(
        "follow_direction", [dict(movement, step=1), dict(stop, step=2), dict(stop, step=3)], 0.01, (0, 0)
    )
    assert (turn["desired_speed"], turn["actual_speed"]) == (2.1, 1.4)
    assert turn["desired_heading_deg"] == pytest.approx(-179)
    assert turn["heading_error_deg"] == pytest.approx(3)
    assert turn["tracking_dwell_s"] == 0.01
    assert not turn["command_changed"] and brake["command_changed"] and not waiting["command_changed"]
    assert brake["command_elapsed_s"] == pytest.approx(0.01)
    assert waiting["command_elapsed_s"] == pytest.approx(0.02)
    assert brake["desired_heading_deg"] is brake["heading_error_deg"] is None
    assert brake["actual_heading_deg"] == pytest.approx(178)
    assert brake["actual_speed"] == 1.4


@pytest.mark.parametrize("dt", [0.01, 0.02])
def test_stride_requires_two_touchdowns_of_same_limb_in_one_moving_command(dt):
    poses = [
        dict(
            step=i + 1,
            root_x=i * 0.03,
            root_y=i * 0.04,
            desired_speed=1.5,
            command_event_id=int(i >= 8),
            rr_floor_down=down,
        )
        for i, down in enumerate([0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1])
    ]
    rows = dashboard_rows("locomote", poses, dt, (3, 4))
    assert all(row["stride_limb"] is None for row in rows[:5] + rows[8:])
    assert rows[5]["stride_limb"] == "rr"
    assert rows[5]["stride_hz"] == pytest.approx(1 / (4 * dt))
    assert rows[7]["stride_m"] == pytest.approx(0.2)
    poses[3].pop("rr_floor_down")
    rows = dashboard_rows("locomote", poses, dt, (3, 4))
    assert all(row["stride_hz"] is None for row in rows)


def test_unavailable_command_and_origin_are_unknown():
    (row,) = dashboard_rows(
        "locomote", [dict(step=1, actual_speed=math.nan, root_x=1, root_y=2)], 0.01, (math.nan, math.nan)
    )
    assert row["actual_speed"] is row["actual_heading_deg"] is row["drift_m"] is None
    assert row["desired_speed"] is row["command_elapsed_s"] is row["tracking_dwell_s"] is None


@pytest.mark.parametrize("pose", [dict(step=2), dict(step=1, time_s=0.02)])
def test_misaligned_steps_are_rejected(pose):
    with pytest.raises(ValueError, match="sync"):
        dashboard_rows("hold", [pose], 0.01, (0, 0))
