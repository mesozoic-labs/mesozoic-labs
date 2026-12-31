"""Exercise the post-verdict probe separately from the original policy panel."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared import config
from environments.shared import recovery_location_probe as probe
from environments.shared.config import build_env
from environments.shared.file_io import sha256_file
from environments.shared.harnesses import freeze_recovery_gate as freeze
from environments.shared.model_id import ModelId
from environments.shared.recovery_evaluation import (
    DEFAULT_SAFE_SET,
    RecoveryBinding,
    roll_recovery_panel,
    write_recovery_evidence,
    zero_action_controller,
)
from environments.shared.recovery_locations import LOCATIONS
from environments.shared.reporting import location_report, write_stage_summary
from environments.shared.result_bundle.inventory import artifact_role
from environments.shared.run_layout import RECOVERY_PANEL_CSV
from environments.shared.species_names import model_ids

from .handoff_choice_helpers import handoff_pair
from .reporting_helpers import make_stage_result

_ROBOT = ModelId("compsognathus_longipes", "robot")
_CLOCK = dict(t_recover_steps=9, dwell_steps=4)


def _short_env(model_id, stage):
    env = build_env(model_id, stage)
    env.max_episode_steps = 65
    env._push_interval_steps = 25
    env._push_jitter_steps = 2
    env._push_duration_steps = 5
    return env


@pytest.mark.parametrize("model_id", model_ids(backend="stable-baselines3"), ids=str)
def test_matched_shoves_reproduce_the_native_center_episode_and_telemetry(model_id):
    with _short_env(model_id, "recover") as env:
        predict = zero_action_controller(env.action_space.shape[0])
        original = roll_recovery_panel(
            env, predict, controller_id="location_probe", episodes=1, seed=14042, telemetry_model=model_id, **_CLOCK
        )
        episodes, events = probe.roll_location_panel(
            env, predict, model_id=model_id, seeds=[14042], safe_set=DEFAULT_SAFE_SET, height_reference=None, **_CLOCK
        )
    assert [row["location"] for row in episodes] == list(LOCATIONS)
    assert all(row["diagnostic_only"] for row in episodes + events)
    assert asdict(original.episodes[0]).items() <= episodes[0].items()
    assert len(events) == 3 * len(original.telemetry) == 6
    for center, original_event in zip(events[:2], original.telemetry, strict=True):
        assert original_event.items() <= center.items()
    for index in range(2):
        matched = [row for row in events if row["push_index"] == index]
        for key in ("panel_seed", "direction_x", "direction_y", "force_n", "start_step", "end_step"):
            assert len({row[key] for row in matched}) == 1
    center, front, rear = events[::2]
    assert center["peak_torque_nm"] == 0
    assert front["peak_torque_nm"] > 0 and rear["peak_torque_nm"] > 0
    assert front["offset_x_m"] == pytest.approx(-rear["offset_x_m"])
    assert front["torque_z_nm"] * rear["torque_z_nm"] < 0
    assert front["force_origin_x_m"] != rear["force_origin_x_m"]
    assert all(row["peak_abs_yaw_deg"] >= 0 for row in episodes)


def test_diagnostic_seeds_move_clear_of_a_custom_certification_panel(tmp_path):
    resolution = {
        "null_manifest": {"zero_action": {"n_episodes": 40}},
        "decision_procedure": {"panel_seed_start": 14041},
    }
    seeds = probe._seeds(tmp_path, resolution)
    assert len(seeds) == 8 and set(seeds).isdisjoint(range(14041, 14081))
    resolution["decision_procedure"]["panel_seed_start"] = 3042
    assert set(probe._seeds(tmp_path, resolution, selection_start=14042)).isdisjoint(range(14042, 14082))


@pytest.mark.parametrize("contents", [b"{", b"[]", b"\xff"])
def test_missing_manifest_is_optional_but_invalid_manifest_warns(tmp_path, caplog, contents):
    assert probe.load_probe(tmp_path) is None
    assert not caplog.records
    (tmp_path / probe.MANIFEST).write_bytes(contents)
    assert probe.load_probe(tmp_path) is None
    assert "Skipping incomplete push location diagnostics" in caplog.text


def test_probe_writes_only_optional_files_and_rejects_stale_inputs(tmp_path, monkeypatch):
    checkpoint, stats = handoff_pair(tmp_path)
    resolution = {
        "task_sha256": "test task",
        "resolution_sha256": "test judge",
        "null_manifest": {"zero_action": {"n_episodes": 40}},
        "decision_procedure": {"panel_seed_start": 3042},
    }
    (tmp_path / "gate_resolution.json").write_text(json.dumps(resolution))
    (tmp_path / "gate_verdict.json").write_text('{"passed": false}')
    binding = RecoveryBinding.from_resolution(
        resolution, checkpoint_sha256=sha256_file(checkpoint), normalization_sha256=sha256_file(stats)
    )
    with _short_env(_ROBOT, "recover") as env:
        predict = zero_action_controller(env.action_space.shape[0])
        reference = roll_recovery_panel(env, predict, controller_id="policy", episodes=1, seed=3042, **_CLOCK)
    write_recovery_evidence(tmp_path, replace(reference, binding=binding))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    calibration = SimpleNamespace(
        safe_set=DEFAULT_SAFE_SET, height_reference_m=None, thresholds=SimpleNamespace(**_CLOCK)
    )
    monkeypatch.setattr(freeze, "_validated_recovery_resolution", lambda *_: (resolution, calibration))
    monkeypatch.setattr(freeze, "policy_controller", lambda *args, **kwargs: predict)
    monkeypatch.setattr(config, "build_env", _short_env)
    probe.run_location_probe(tmp_path, _ROBOT, "ppo")
    assert all(p.read_bytes() == data for p, data in before.items())
    for name in (probe.EPISODES, probe.EVENTS, probe.MANIFEST, probe.REPORT):
        assert artifact_role("stage", name) == "probe"
    assert artifact_role("stage", RECOVERY_PANEL_CSV) == "evidence"
    report = (tmp_path / probe.REPORT).read_text()
    assert "8 matched seeds" in report
    result = make_stage_result(
        name="recover",
        gate_kind="recover_quality/v1",
        recovery_successes=0,
        recovery_episodes=1,
        recovery_success_lcb=0.0,
        recovery_paired_delta_lcb=0.0,
        publication_gate_passed=False,
        gate_passed=False,
    )
    result["stage"] = "recover"
    summary = write_stage_summary(tmp_path, result, _ROBOT, "PPO").read_text()
    assert report in summary and "survived  0/1 episodes" in summary
    episodes, events = probe.load_probe(tmp_path)
    assert len(episodes) == 24 and len(events) == 48
    assert all(asdict(binding).items() <= row.items() for row in episodes + events)
    assert probe.example_seed(tmp_path, str(checkpoint), str(stats)) in range(14042, 14050)
    assert probe.example_seed(tmp_path, str(stats), str(checkpoint)) is None
    (tmp_path / probe.EVENTS).write_text("incomplete")
    assert probe.load_probe(tmp_path) is None
    assert not location_report.summary_lines(tmp_path)
    assert probe.example_seed(tmp_path, str(checkpoint), str(stats)) is None
    stats.write_bytes(b"replacement")
    probe.run_location_probe(tmp_path, _ROBOT, "ppo")
    assert not (tmp_path / probe.REPORT).exists() and not (tmp_path / probe.MANIFEST).exists()


def test_replay_seed_requires_delivery_at_all_locations_and_prefers_a_change(tmp_path, monkeypatch):
    checkpoint, stats = handoff_pair(tmp_path)
    rows = [
        dict(
            panel_seed=str(seed),
            location=location,
            n_pushes="1",
            success="True",
            checkpoint_sha256=sha256_file(checkpoint),
            normalization_sha256=sha256_file(stats),
        )
        for seed in (14042, 14043)
        for location in LOCATIONS
    ]
    monkeypatch.setattr(probe, "load_probe", lambda stage: (rows, []))
    assert probe.example_seed(tmp_path, str(checkpoint), str(stats)) == 14042
    rows[-1]["success"] = "False"
    assert probe.example_seed(tmp_path, str(checkpoint), str(stats)) == 14043
    rows[-1]["n_pushes"] = rows[0]["n_pushes"] = "0"
    assert probe.example_seed(tmp_path, str(checkpoint), str(stats)) is None


def test_unmeasured_rejudgement_invalidates_the_old_comparison(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("Cannot run the diagnostic without a measured policy panel")

    monkeypatch.setattr(probe, "_measure", unexpected)
    for name in (probe.REPORT, probe.MANIFEST, probe.EVENTS, probe.EPISODES):
        (tmp_path / name).write_text("stale")
    probe.run_location_probe(tmp_path, _ROBOT, "ppo", measured=False)
    assert not list(tmp_path.iterdir())


def test_probe_failure_cannot_leak_rng_state_or_a_stale_report(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from environments.shared import reporting

    # In a fresh process, importing a diagnostic dependency can itself consume randomness.
    def first_import(name):
        if name != "location_report":
            raise AttributeError(name)
        random.random()
        return location_report

    monkeypatch.delattr(reporting, "location_report")
    monkeypatch.setattr(reporting, "__getattr__", first_import, raising=False)

    def fail(*args):
        random.random()
        np.random.rand()
        torch.rand(2)
        raise RuntimeError("incomplete")

    monkeypatch.setattr(probe, "_measure", fail)
    (tmp_path / probe.REPORT).write_text("stale")
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    probe.run_location_probe(tmp_path, _ROBOT, "ppo")
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert torch.equal(torch.get_rng_state(), before[2])
    assert not (tmp_path / probe.REPORT).exists()
    assert probe.load_probe(tmp_path) is None
