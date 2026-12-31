"""Task contract and the archived Hold tasks, with a small stand-in for the simulator."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from deploy.batch.tasks import RESULTS, Request, archived_hold, hold_recovery

SPECIES = "triceratops_horridus"


def request_file(tmp_path, **changes):
    record = dict(
        species=SPECIES, behavior="hold", seeds=[42, 43], parameters={}, runs=[], output=str(tmp_path / "out")
    )
    path = tmp_path / "request.json"
    path.write_text(json.dumps({**record, **changes}))
    return path


def test_request_round_trip_and_results(tmp_path):
    runs = [{"run_id": "a", "seed": 42, "path": "/in/0"}, {"run_id": "b", "seed": 43, "path": "/in/1"}]
    request = Request.load(request_file(tmp_path, runs=runs, parameters={"scale": 0.25}))
    assert [str(r.path) for r in request.runs] == ["/in/0", "/in/1"]
    assert request.settings(scale=1.0, reset_start=3042) == {"scale": 0.25, "reset_start": 3042}
    with pytest.raises(ValueError, match="Unknown parameters: scale"):
        request.settings(reset_start=3042)
    request.write([(True, {"clean": 40}), (None, {"drift": 0.5})])
    assert json.loads((tmp_path / "out" / RESULTS).read_text()) == [
        {"seed": 42, "passed": True, "metrics": {"clean": 40}},
        {"seed": 43, "passed": None, "metrics": {"drift": 0.5}},
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [(True, {})],
        [(True, {}), ("yes", {})],
        [(True, {}), (True, {"Bad": 1})],
        [(True, {}), (True, {"note": "text"})],
        [(True, {}), (True, {"x": float("nan")})],
    ],
)
def test_invalid_results_are_refused(tmp_path, rows):
    request = Request.load(request_file(tmp_path))
    with pytest.raises(ValueError):
        request.write(rows)
    assert not (tmp_path / "out" / RESULTS).exists()


@pytest.mark.parametrize("task,behavior", [("hold_heading", "hold"), ("hold_recovery", "recover")])
def test_offline_check_runs_the_real_model_without_inputs(tmp_path, task, behavior):
    path = request_file(tmp_path, behavior=behavior, parameters={"scale": 0.25})
    command = [sys.executable, "-m", f"deploy.batch.tasks.{task}", str(path), "--check"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "Verified triceratops_horridus/anatomical Hold task" in result.stdout
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "parameters", [{"scale": 0}, {"scale": 1.5}, {"scale": True}, {"reset_start": -1}, {"sale": 1}]
)
def test_bad_parameters_stop_before_any_simulation(tmp_path, parameters):
    from deploy.batch.tasks import hold_heading

    request = Request.load(request_file(tmp_path, parameters=parameters), check=True)
    with pytest.raises(ValueError):
        hold_heading.run(request)


def test_archived_policy_must_match_its_verdict(tmp_path):
    protocol = object.__new__(archived_hold.HoldProtocol)
    stage = tmp_path / archived_hold.HOLD
    (stage / "evaluation").mkdir(parents=True)
    (stage / "checkpoints").mkdir()
    (stage / "checkpoints/best_model.zip").write_bytes(b"changed")
    handoff = {"checkpoint": "best_model.zip", "checkpoint_sha256": "sha256:" + "0" * 64}
    (stage / "evaluation/hold_heading_report.json").write_text(json.dumps({"handoff": handoff}))
    with pytest.raises(ValueError, match="differs from its verdict"):
        protocol.load(tmp_path)


def test_controls_reject_a_changed_replay(monkeypatch):
    protocol = object.__new__(archived_hold.HoldProtocol)
    protocol.gate, protocol.horizon = None, 1000
    measured = dict(window_displacement_m=0.01, min_foot_load_share=0.2, min_support_geom_coverage=0.6)
    episode = {"seed": 3042, "clean": True, "length": 1000, **measured}
    report = {"headings": [{"yaw_deg": yaw, "episode_evidence": [episode]} for yaw in (-45.0, 0.0, 45.0)]}
    calls = []

    def replay(policy, yaw, start, count, scale):
        calls.append((yaw, start, count, scale))
        return [SimpleNamespace(metrics=SimpleNamespace(length=1000, **measured))]

    protocol.replay = replay
    monkeypatch.setattr(archived_hold, "classify_stance_episode", lambda *args, **kwargs: ())
    protocol.verify_controls((None, report))
    assert calls == [(0.0, 3042, 1, 1.0), (45.0, 3042, 1, 1.0)]
    measured["window_displacement_m"] = 0.02
    with pytest.raises(ValueError, match="window_displacement_m changed"):
        protocol.verify_controls((None, report))


def test_recovery_pairs_resets():
    def row(success, recovered, delays):
        return dict(success=success, full_horizon=True, pushes=3, recovered=recovered, delays_ms=delays)

    policy = [row(True, 3, [100, 200, 300]), row(False, 0, []), row(True, 3, [100, 100, 100])]
    zero = [row(False, 1, [50]), row(True, 3, [1, 1, 1]), row(True, 3, [1, 1, 1])]
    assert hold_recovery.compare(policy, zero) == {
        "success": 2,
        "zero_success": 2,
        "wins": 1,
        "losses": 1,
        "pushes": 9,
        "recovered": 6,
        "median_ms": 100,
    }
    assert "median_ms" not in hold_recovery.compare([row(False, 0, [])], [row(False, 0, [])])
