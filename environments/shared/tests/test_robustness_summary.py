"""A paired change counts the same reset in two conditions, including any falls."""

import json
import math

import pytest

from environments.shared.reporting.robustness_summary import render_summary, summarize

_MANIFEST = {
    "controller": "guide",
    "panel": "development",
    "runtime_s": 65.0,
    "evaluation": {"randomize_friction": [0.6, 1.0], "actuation_delay_eval_s": 0.01},
    "suite": {
        "conditions": {
            "baseline": {},
            "stress": {"delay_ms": 30},
            "unchanged": {"payload_kg": 0},
            "a": {"friction": 0.4},
            "b": {"payload_kg": 1.0},
        }
    },
}


def _episode(seed: int, condition: str, *reasons: str) -> dict:
    return {
        "seed": seed,
        "condition": condition,
        "success": not reasons,
        "survived": "fall" not in reasons,
        "failures": list(reasons),
        "stop_exposed": seed == 2,
        "turn_exposed": "fall" not in reasons,
        "observed_restarts": int(seed == 2),
        "settled_restarts": int(seed == 2 and not reasons),
        "tracking_fraction": 0.8,
        "stance_slip_speed_mps": 0.003,
        "min_pair_alternation_index": None,
        "peak_1s_load_ratio": None if "fall" in reasons else 1.0,
        "over_rating_drives": [],
    }


def test_summary_pairs_by_seed_and_preserves_early_failures() -> None:
    seeds = [1, 2, 3, 4]
    conditions = ["baseline", "stress", "unchanged"]
    rows = [
        _episode(3, "stress", "turn"),
        _episode(1, "stress", "fall", "turn"),
        _episode(4, "stress"),
        {**_episode(2, "stress"), "peak_1s_load_ratio": 1.1, "over_rating_drives": ["knee"]},
    ]
    for name in ("baseline", "unchanged"):
        rows.extend([_episode(1, name), _episode(2, name, "stop"), _episode(3, name), _episode(4, name)])
    summary = summarize(rows, seeds, conditions)
    assert summary == summarize(rows[::-1], seeds[::-1], conditions[::-1])
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["diagnostic_only"] and summary["episodes"] == 12
    assert summary["worst_conditions"] == ["stress"]
    stress = summary["conditions"]["stress"]
    assert stress["survival_rate"] == 0.75 and stress["success_rate"] == 0.5
    assert stress["turn_episodes"] == 3 and stress["stop_episodes"] == 1
    assert stress["settled_restarts"] == stress["observed_restarts"] == 1
    assert stress["failure_counts"] == {"turn": 2, "fall": 1}
    assert stress["over_rating_drive_counts"] == {"knee": 1}
    assert stress["lost_seeds"] == [1, 3] and stress["rescued_seeds"] == [2]
    assert stress["success_delta_pp"] == -25
    low, high = stress["success_delta_ci95_pp"]
    assert low < -25 < high
    assert stress["metrics"]["peak_1s_load_ratio"]["measured"] == 3
    assert stress["over_rating_episodes"] == 1 and stress["max_1s_load_ratio"] == 1.1
    assert stress["metrics"]["min_pair_alternation_index"] == {"mean": None, "measured": 0}
    # Resampling two independent arms could produce a spurious interval here.
    same = summary["conditions"]["unchanged"]
    assert same["lost"] == same["rescued"] == same["success_delta_pp"] == 0
    assert same["success_delta_ci95_pp"] == [0.0, 0.0]
    text = render_summary(summary, _MANIFEST)
    assert "Delay 30 ms" in text and "Payload 0 kg" in text and "10 ms" in text
    assert "2/4 (50.0%)" in text and "1/3" in text and "3.00" in text
    assert "Lost seeds [1, 3]" in text and "Rescued seeds [2]" in text
    assert "Above rating on seeds [2]" in text
    assert "zero-width interval" in text and "65.0 s" in text and "diagnostic only" in text


def test_worst_ties_and_unmeasured_loads() -> None:
    conditions = ["baseline", "a", "b"]
    rows = [_episode(1, "baseline"), _episode(1, "a", "fall"), _episode(1, "b", "fall")]
    summary = summarize(rows, [1], conditions)
    assert summary["worst_conditions"] == ["a", "b"]
    assert summary["conditions"]["a"]["success_delta_ci95_pp"] == [-100.0, -100.0]
    text = render_summary(summary, _MANIFEST)
    assert "0/0" not in text and "Friction 0.4" in text and "Payload 1 kg" in text


def test_incomplete_or_ambiguous_pairs_are_refused() -> None:
    pair = [_episode(1, "baseline"), _episode(1, "test")]
    conditions = ["baseline", "test"]
    with pytest.raises(ValueError, match="Missing baseline"):
        summarize(pair[1:], [1], conditions)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(pair + pair, [1], conditions)
    with pytest.raises(ValueError, match="Unexpected"):
        summarize(pair, [2], conditions)
    with pytest.raises(ValueError, match="distinct reset seeds"):
        summarize(pair, [1, 1], conditions)
    with pytest.raises(ValueError, match="distinct stress"):
        summarize(pair, [1], ["baseline", "baseline"])


@pytest.mark.parametrize(
    "invalid",
    [
        {"survived": False},
        {"success": "true"},
        {"failures": "turn"},
        {"settled_restarts": 1},
        {"tracking_fraction": math.inf},
        {"peak_1s_load_ratio": math.nan},
    ],
)
def test_invalid_rows_are_refused(invalid: dict) -> None:
    with pytest.raises(ValueError):
        summarize([_episode(1, "baseline"), {**_episode(1, "stress"), **invalid}], [1], ["baseline", "stress"])
