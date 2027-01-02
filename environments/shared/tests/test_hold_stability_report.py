"""Read-only stability reports, including a short real T. rex panel."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.config import load_stage_config
from environments.shared.gait.hold_stability import actuator_work
from environments.shared.model_id import ModelId
from environments.shared.reporting import stance_report
from environments.shared.scripts import hold_stability_report as cli
from environments.shared.species_registry import env_class
from environments.shared.task_fingerprint import TaskFingerprintError, stage_task_fingerprint

TYRANNOSAURUS_REX = ModelId("tyrannosaurus_rex", "anatomical")
ARGS = ["--species", TYRANNOSAURUS_REX.species, "--embodiment", TYRANNOSAURUS_REX.embodiment]


def test_work_preserves_within_step_reversal_and_excludes_settling():
    trace = SimpleNamespace(
        actuator_force_substep=np.array([[[500], [500]], [[-2], [2]]]),
        actuator_velocity_substep=np.ones((2, 2, 1)),
        dt=0.01,
        length=2,
        frame_skip=2,
        terminated=False,
    )
    assert actuator_work(trace, settle_steps=1) == pytest.approx(0.02)
    trace.actuator_velocity_substep = None
    with pytest.raises(ValueError, match="actuator samples"):
        actuator_work(trace, settle_steps=1)


def test_pyramidal_cone_is_not_misreported_as_zero_slide():
    model = ModelId("triceratops_horridus", "anatomical")
    with pytest.raises(stance_report.StanceGateReportError, match="elliptic contact cone"):
        stance_report.run_panel(
            model,
            predict=lambda _: pytest.fail("unsupported contact model reached inference"),
            episodes=1,
            seed=2042,
            settle_steps=50,
            horizon=150,
            env_kwargs=load_stage_config(model, "hold")["env_kwargs"],
            floor_truth=True,
            measure_stability=True,
        )


def test_diagnostic_has_no_effect_on_an_existing_rollout_and_unpriced_work_matches():
    kw = dict(load_stage_config(TYRANNOSAURUS_REX, "hold")["env_kwargs"], max_episode_steps=150)
    predict = stance_report._zero_action_predict(env_class(TYRANNOSAURUS_REX), kw)

    def panel(**extra):
        return stance_report.run_panel(
            TYRANNOSAURUS_REX,
            predict=predict,
            episodes=1,
            seed=2042,
            settle_steps=50,
            horizon=150,
            env_kwargs=kw,
            **extra,
        )

    with pytest.raises(ValueError, match="floor_truth"):
        panel(measure_stability=True)
    original = panel(floor_truth=True)
    current = panel(floor_truth=True, measure_stability=True)
    assert "hold_scale" not in original
    assert original["measurement"] == current["measurement"]
    assert original["rewards"].tolist() == current["rewards"].tolist()
    first = original["episodes"][0]["biped_hold"]
    assert "hold_loaded_slip_m" not in first
    row = current["episodes"][0]["biped_hold"]
    assert row["hold_work_j"] == first["hold_work_j"]
    assert row["hold_loaded_slip_m"] > 0
    assert row["slip_pct_sole"] == pytest.approx(row["hold_loaded_slip_m"] * 100 / 0.084)
    assert np.isfinite(row["xcom_tip_margin_min_m"])
    kw["hold_work_weight"] = 0
    free = panel(floor_truth=True, measure_stability=True)["episodes"][0]["biped_hold"]
    for k in ("hold_work_j", "hold_loaded_slip_m", "window_path_length_m"):
        assert free[k] == pytest.approx(row[k])


def test_pair_cli_refuses_unbound_checkpoint_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_load_policy", lambda *_a, **_k: pytest.fail("loaded before checking identity"))
    with pytest.raises(TaskFingerprintError, match="no task fingerprint"):
        cli.measure_pair(TYRANNOSAURUS_REX, tmp_path / "model.zip", tmp_path / "v.pkl", seed=1, episodes=1)


def test_pair_reports_failures_separately(tmp_path, monkeypatch, capsys):
    model, norm = tmp_path / "model.zip", tmp_path / "stats.pkl"
    model.write_bytes(b"policy")
    norm.write_bytes(b"statistics")
    task = stage_task_fingerprint(
        TYRANNOSAURUS_REX, "hold", env_kwargs=load_stage_config(TYRANNOSAURUS_REX, "hold")["env_kwargs"]
    )
    monkeypatch.setattr(cli, "read_checkpoint_task_fingerprint", lambda *_: task)
    monkeypatch.setattr(cli, "_load_policy", lambda *a, **k: (object(), "test"))
    metrics = SimpleNamespace(window_displacement_m=0.01, max_foot_slide_m=0.02, min_foot_load_share_windowed=0.42)
    full = dict(
        window_path_length_m=0.04,
        total_loaded_slip_m=0.02,
        hold_loaded_slip_m=0.01,
        hold_work_j=0.4,
        action_oscillation_rms=0.001,
    )

    def rollout(_model, **kwargs):
        assert kwargs["measure_stability"] and kwargs["floor_truth"]
        return dict(
            measurement={"dt": 0.01},
            hold_scale={"stance_width_m": 0.18},
            terminations={"nosedive": 1, "truncated": 1},
            episodes=[
                dict(seed=5042, length=214, reached_horizon=False, terminated=True),
                dict(seed=5043, length=1000, reached_horizon=True, terminated=False, biped_hold=full),
            ],
            stance_metrics=[None, metrics],
        )

    monkeypatch.setattr(cli, "run_panel", rollout)
    cli.main([*ARGS, "--pair", str(model), str(norm), "--episodes", "2"])
    report = json.loads(capsys.readouterr().out)
    assert report["diagnostic_only"]
    assert report["summary"]["full_horizon_episodes"] == 1
    assert "hold_loaded_slip_m" not in report["episodes"][0]
    assert report["episodes"][1]["hold_loaded_slip_m"] == 0.01
    assert report["terminations"]["nosedive"] == 1


def test_selection_cli_never_writes_a_choice(tmp_path, monkeypatch, capsys):
    def preview(model_id, stage, **kwargs):
        assert model_id == TYRANNOSAURUS_REX and stage == "hold"
        assert kwargs["stability_preview"]
        assert kwargs["final_stem"] == tmp_path / "stage1_final"
        return {"selected": "robust_best_model"}

    monkeypatch.setattr(cli, "choose_stance_heading_handoff", preview)
    (tmp_path / "stage1_final.zip").touch()
    args = [*ARGS, "--selection-dir", str(tmp_path)]
    cli.main(args)
    assert json.loads(capsys.readouterr().out)["selection_preview"]["selected"] == "robust_best_model"
    assert not (tmp_path / "handoff_choice.json").exists()
    with pytest.raises(SystemExit):
        cli.main([*args, "--seed", "3042"])
    (tmp_path / "stage2_final.zip").touch()
    with pytest.raises(ValueError, match="one stage"):
        cli.preview_selection(TYRANNOSAURUS_REX, tmp_path)
