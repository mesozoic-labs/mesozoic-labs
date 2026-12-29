import json
from unittest.mock import Mock

import pytest

from deploy.batch import timing, worker
from environments.shared.live_progress import progress_sink


@pytest.mark.parametrize("swimming,reserve", [(True, 8), (False, 4)])
def test_late_slowdown_and_stage_reset(monkeypatch, swimming, reserve):
    timer = Mock(return_value=0)
    monkeypatch.setattr(timing, "time", Mock(monotonic=timer))
    monkeypatch.setattr(timing, "START", 0)
    monkeypatch.setenv("MESO_TIMEOUT_HOURS", "48")
    clock = timing.Clock(42, swimming)

    def at(hour, step):
        timer.return_value = hour * 3600
        return clock.sample("hold", dict(state="training", steps=step, target=2_000_000), saved=True)

    assert "remaining_hours" not in at(0, 500000)
    assert at(1, 1_000_000)["remaining_hours"] == 2 + reserve
    for i in range(1, 6):
        result = at(1 + i * 3, 1_000_000 + 50_000 * i)
    assert result["at_risk"] and result["remaining_hours"] == 45 + reserve
    assert "remaining_hours" not in clock.sample("hold", dict(state="screening", steps=2_000_000, target=2_000_000))
    assert "remaining_hours" not in clock.sample("recover", dict(state="training", steps=0, target=1000))


@pytest.mark.parametrize("value", ["-3600s", "0s", "100s", "3600", None])
def test_invalid_prior_limits_fail_closed(value):
    with pytest.raises(ValueError):
        timing.inherited_hours(value)


@pytest.mark.parametrize("state", ["complete", "stopped"])
def test_final_land_policy_starts_post_training_before_report_review(monkeypatch, state):
    row = dict(state=state, steps=1024, target=1024, latest_checkpoint="final.zip")
    event = timing.Clock(42, False).sample("hold", row, saved=True)
    assert event["phase"] == "post_training" and event["training_state"] == state
    assert timing.Clock(42, True).sample("hold", row, saved=True)["phase"] == state
    assert timing.Clock(42, False).sample("hold", dict(row, state="interrupted"))["phase"] == "interrupted"
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    session.clock = Mock()
    events = []
    session.clock.event.side_effect = events.append
    monkeypatch.setattr(worker.TrainingSession, "report", lambda _: events.append("review"))
    session.report()
    assert events == ["reviewing_report", "review", "report_reviewed"]


def test_timing_failure_never_disables_future_checkpoints(caplog):
    session = worker.WorkerSession.__new__(worker.WorkerSession)
    session.saved = 0
    session._save = Mock()
    session.clock = Mock()
    session.clock.sample.side_effect = OverflowError("private details")
    callback = progress_sink(lambda row: session.observe("hold", row))
    for step in (50_000, 100_000):
        callback(dict(steps=step, target=150_000, state="training"))
    assert session._save.call_count == 2
    assert session.clock.sample.call_count == 1
    assert "Backups continue" in caplog.text and "private" not in caplog.text


def test_batch_times_only_actual_handoff_selection_and_leaves_no_observer(tmp_path, monkeypatch, capsys):
    from environments.shared.reporting import handoff_choice, stage_artifacts

    session = worker.WorkerSession.__new__(worker.WorkerSession)
    session.clock = timing.Clock(42, False)
    monkeypatch.setattr(handoff_choice, "recorded_choice_problem", Mock(side_effect=["missing", None, "missing"]))
    monkeypatch.setattr(handoff_choice, "choose_handoff", Mock(return_value={"winner": "final"}))

    def choose():
        return stage_artifacts.ensure_handoff_choice(
            model_id=worker.require_model_id("velociraptor_mongoliensis", "anatomical"),
            stage=1,
            stage_config={"curriculum_kwargs": {"gate_kind": handoff_choice.STANCE_HEADING_GATE_KIND}},
            model_dir=tmp_path,
        )

    def train(_):
        assert choose() == {"winner": "final"}
        assert choose() is None  # The judge reuses the choice.

    monkeypatch.setattr(worker.TrainingSession, "run", train)
    session.run()
    assert choose() == {"winner": "final"}  # Outside Batch.
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["phase"] for event in events] == ["selecting", "selection_finished", "session_finished"]
    assert all(event["seed"] == 42 and event["utc"] for event in events)
    assert events[0]["stage_reference"] == 1
