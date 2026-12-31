"""Surface training settings and logged per-episode draws in JSON and standalone HTML."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from environments.shared.reporting import training_history as history


def test_configured_ranges_and_measured_draws_survive_history_export(tmp_path: Path) -> None:
    settings = {
        "randomize_friction": [0.6, 1.0],
        "randomize_body_mass_scale": [0.9, 1.1],
        "actuation_delay_range_s": [0, 0.02],
        "actuation_delay_eval_s": 0.01,
        "observation_noise_std": {"joint_position": 0.005},
        "observation_noise_eval": True,
    }
    record = {"name": "follow_direction", "reward_weights": settings}
    (tmp_path / "stage_config.json").write_text(json.dumps(record), encoding="utf-8")
    with (tmp_path / "train_episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timesteps", "cause", "domain_randomization"])
        writer.writerow([100, "truncated", ""])  # Retained from a session without sampling telemetry.
        for step, cause, friction, delay in [(200, "fallen", 0.65, 0.014), (300, "truncated", 0.85, 0.002)]:
            draws = {"friction": friction, "body_mass_scale": [0.95, 1.05], "actuation_delay_s": delay}
            writer.writerow([step, cause, json.dumps(draws)])

    run = history.load_run_history(tmp_path, read_std=False)
    document = history.summary([run], title="test", marks=[], smooth=1)
    report = json.loads(json.dumps(document, allow_nan=False))["runs"][0]["domain_randomization"]
    assert report["status"] == "enabled"
    assert report["configured"] == settings
    assert report["sampled_episodes"] == 2 and report["episodes"] == 3
    assert report["observed"]["friction"]["mean"] == 0.75
    assert report["observed"]["body_mass_scale"]["count"] == 4
    assert report["observed"]["actuation_delay_s"]["max"] == 0.014
    html = history.render_html(document, [])
    assert "follow_direction · Enabled" in html and "2 of 3 training episodes" in html
    assert "joint_position" in html and "0.005" in html
    assert "<td>0.65</td><td>0.75</td><td>0.1</td><td>0.85</td><td>2</td><td>2</td>" in html
    assert html.count('title="actuation_delay_range_s"') == 1
    assert html.count('<svg class="histogram"') == 3
    assert 'aria-label="Draw counts from 0.6 to 1' in html and "0.64 to 0.68" in html


def test_history_distinguishes_unknown_and_disabled_and_escapes_stage_changes(tmp_path: Path) -> None:
    old = history.load_run_history(tmp_path, label="old", read_std=False)
    assert old.domain_randomization["status"] == "unknown"
    current = history.RunHistory(stage_dir=tmp_path, label="current")
    current.domain_randomization = {
        "status": "disabled",
        "previous_stage": "<hold>",
        "changes": {"randomize_payload_kg": {"before": [0, 0.75], "after": None}},
        "warnings": ["<warning>"],
    }
    document = history.summary([old, current], title="test", marks=[], smooth=1)
    html = history.render_html(document, [])
    assert "old · Unknown" in html and "current · Disabled" in html
    assert "&lt;hold&gt;" in html and "&lt;warning&gt;" in html
    assert "<hold>" not in html and "<warning>" not in html
    assert "0.75" in html and "→" in html
    assert '<svg class="histogram"' not in html


def test_fixed_level_has_statistics_without_a_distribution_chart(tmp_path: Path) -> None:
    record = {"reward_weights": {"actuation_delay_range_s": [0.01, 0.01]}}
    (tmp_path / "stage_config.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "train_episodes.csv").write_text(
        'timesteps,cause,domain_randomization\n100,truncated,"{""actuation_delay_s"":0.01}"\n', encoding="utf-8"
    )
    run = history.load_run_history(tmp_path, read_std=False)
    document = history.summary([run], title="fixed", marks=[], smooth=1)
    html = history.render_html(document, [])
    assert "(fixed)" in html and "<td>0.01</td><td>0.01</td><td>0</td><td>0.01</td>" in html
    assert '<svg class="histogram"' not in html
