"""Response diagnostics must neither move the animal nor change a verdict."""

from __future__ import annotations

import csv
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.config import build_env
from environments.shared.curriculum.gate_resolver import build_gate_resolution, write_gate_resolution
from environments.shared.curriculum.recovery_gate import RecoveryGateThresholds
from environments.shared.recovery_evaluation import (
    DEFAULT_SAFE_SET,
    RecoveryBinding,
    posture_violations,
    roll_recovery_panel,
    write_recovery_evidence,
    zero_action_controller,
)
from environments.shared.recovery_telemetry import RecoveryTrace, Sample
from environments.shared.reporting import recovery_report
from environments.shared.species_names import model_ids


def _trace(mask, starts=(1, 6, 11)):
    env = SimpleNamespace(
        dt=0.01,
        max_episode_steps=12,
        data=SimpleNamespace(qpos=[0, 0, 1]),
        _push_schedule_starts=starts,
        _push_duration_steps=2,
        _push_force_n=12,
        _push_schedule_directions=[(1, 0)] * len(starts),
    )
    trace = RecoveryTrace(env, safe_set=DEFAULT_SAFE_SET, height_reference=1, t_recover_steps=2, dwell_steps=3)
    trace.samples = [Sample(0, 0, 1, 0, 0, (1, 1), () if v == "1" else ("speed",), 0, 0) for v in mask]
    return trace


def test_event_windows_and_late_push():
    first, second, last = _trace("000001110111").events()
    assert first.recovered and first.recovery_step == 5 and first.overlap
    assert second.recovered and second.recovery_step == 9 and second.overlap
    assert last.delivered and not last.scored and last.failure_reason == "late"
    assert last.recovered is None


@pytest.mark.parametrize(
    ("mask", "reason"), [("00000000", "entry_missed"), ("00011000", "dwell_interrupted"), ("0001", "window_cut_short")]
)
def test_miss_reasons_and_unreached(mask, reason):
    first, _, last = _trace(mask).events()
    assert first.failure_reason == reason and first.recovered is False
    assert not last.delivered and last.failure_reason == "unreached"


def test_posture_violations_preserve_nonfinite_failure():
    assert posture_violations([1, 0, 0, 1], DEFAULT_SAFE_SET, 1) == ()
    assert posture_violations([np.nan, 0.5, 1, 0], DEFAULT_SAFE_SET, 1) == ("height", "tilt", "speed", "support")


def test_touchdown_and_air_time_come_from_floor_substeps():
    floor = SimpleNamespace(
        length=12,
        body_weight_n=200,
        frame_skip=5,
        labels=("fr", "fl", "rr", "rl"),
        leg_down_frac=np.array([[1] * 4] * 2 + [[0] * 4] * 2 + [[1] * 4] * 8),
        total_floor_max=np.array([200] * 4 + [610] + [200] * 7),
        feet_airborne_substeps=np.array([0, 0, 4, 5] + [0] * 8),
    )
    first, _, last = _trace("000001110111").rows(floor)
    assert first["paired_landings"] == 2 and first["touchdowns"] == 4
    assert first["peak_landing_bw"] == pytest.approx(3.05)
    assert first["airborne_s"] == pytest.approx(0.018)
    assert first["confirmed_step"] == 7 and first["motion_end_step"] == 6
    assert last["delivered_steps"] == 1 and last["partial"] and last["recovered"] is None
    assert first["drift_after_confirmation_m"] is None
    trace = _trace("111111111111", starts=(1, 9))
    trace.samples = [replace(s, x=i / 100) for i, s in enumerate(trace.samples)]
    a, b = trace.rows(floor)
    assert a["displacement_m"] == pytest.approx(0.05)
    assert a["drift_after_confirmation_m"] == pytest.approx(0.03)
    assert b["pre_push_drift_m"] == pytest.approx(0.08)


@pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)
def test_telemetry_is_passive_and_bound_to_the_scored_panel(tmp_path, model_id):
    with build_env(model_id, "recover") as env:
        env.max_episode_steps = 65
        env._push_interval_steps = 25
        env._push_jitter_steps = 2
        env._push_duration_steps = 5
        predict = zero_action_controller(env.action_space.shape[0])
        args = dict(controller_id="policy", episodes=2, seed=3042, t_recover_steps=9, dwell_steps=4)
        plain = roll_recovery_panel(env, predict, **args)
        qpos = env.data.qpos.copy()
        measured = roll_recovery_panel(env, predict, telemetry_model=model_id, **args)
        np.testing.assert_array_equal(env.data.qpos, qpos)
        assert plain == measured and not plain.telemetry
        assert len(measured.telemetry) == 4
        first = measured.telemetry[0]
        assert first["impulse_ns"] == pytest.approx(first["force_n"] * 5 * env.dt)
        assert first["control_dt_s"] == env.dt
    resolution = build_gate_resolution(
        task_fingerprint={"task_sha256": "task", **model_id.record()},
        thresholds=RecoveryGateThresholds(0.5, 9, 4, min_paired_success_delta_lcb=0.1),
        null_evidence={name: replace(measured, controller_id=name) for name in ("zero_action", "brace")},
        panel_seed_start=3042,
        evaluation_spec={"required_paired_nulls": ["zero_action", "brace"]},
    )
    write_gate_resolution(tmp_path, resolution)
    bound = replace(measured, binding=RecoveryBinding("pair", "stats", "task", resolution["resolution_sha256"]))
    paths = write_recovery_evidence(tmp_path, bound)
    with paths["events"].open() as f:
        events = list(csv.DictReader(f))
    assert all(r["resolution_sha256"] == resolution["resolution_sha256"] for r in events)
    assert sum(r["scored"] == "True" for r in events) == len(measured.shoves)
    lines = "\n".join(recovery_report.summary_lines(tmp_path))
    assert "by world direction" in lines and "paired landings" in lines
    assert "Frozen zero action" in lines and "Frozen brace" in lines and "paired gain LCB95 0.1000" in lines
    paths["events"].write_text(paths["events"].read_text().replace("pair,stats", "different,stats"))
    assert recovery_report.summary_lines(tmp_path) == []


def test_replay_examples_require_the_selected_pair_and_preserve_episode_outcomes(tmp_path):
    from environments.shared.file_io import sha256_file
    from environments.shared.recovery_evaluation import RecoveryPanelEvidence, judge_recovery_episode

    checkpoint, stats = tmp_path / "selected.zip", tmp_path / "stats.pkl"
    checkpoint.write_bytes(b"policy")
    stats.write_bytes(b"normalization")
    binding = RecoveryBinding(sha256_file(checkpoint), sha256_file(stats), "task", "judge")
    episodes, shoves, rows = [], [], []
    floor = SimpleNamespace(
        length=12,
        body_weight_n=100,
        frame_skip=5,
        labels=("l", "r"),
        leg_down_frac=np.ones((12, 2)),
        total_floor_max=np.full(12, 100),
        feet_airborne_substeps=np.zeros(12),
    )
    for i, mask in enumerate(["111111111111", "000001111111", "000000000000"]):
        trace = _trace(mask, starts=(1,))
        identity = dict(controller_id="policy", episode=i + 1, panel_seed=42 + i)
        episode, pushes = judge_recovery_episode(
            **identity,
            schedule=trace.schedule,
            safe_mask=[x == "1" for x in mask],
            reward=5,
            terminated=False,
            truncated=True,
            termination_reason="",
            horizon=12,
            t_recover_steps=2,
            dwell_steps=3,
        )
        episodes.append(episode)
        shoves.extend(pushes)
        rows.extend({**identity, **r} for r in trace.rows(floor))
    evidence = RecoveryPanelEvidence(
        "policy", tuple(episodes), tuple(shoves), dict(DEFAULT_SAFE_SET), binding=binding, telemetry=tuple(rows)
    )
    write_recovery_evidence(tmp_path, evidence)
    write_recovery_evidence(
        tmp_path,
        replace(evidence, controller_id="hold", telemetry=(), binding=replace(binding, checkpoint_sha256="parent")),
    )
    assert recovery_report.example_seeds(tmp_path, str(checkpoint), str(stats)) == [43, 44]
    report = "\n".join(recovery_report.summary_lines(tmp_path))
    assert "gained 0 and lost 0" in report and "entry missed 1" in report and "speed 1" in report
    recovery_report.plot_panel(tmp_path, tmp_path / "panel.png")
    assert (tmp_path / "panel.png").read_bytes().startswith(b"\x89PNG")
    checkpoint.write_bytes(b"other")
    assert recovery_report.example_seeds(tmp_path, str(checkpoint), str(stats)) == []
