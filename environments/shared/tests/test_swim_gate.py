"""Held-out paired swimming certification for both anatomical swimmers."""

import hashlib
import json
from collections import Counter

import pytest

from environments.shared import swimmer_config
from environments.shared.motion import swim_gate
from environments.shared.motion.swim_screen import DECISION_S, horizon_s
from environments.shared.motion.train_marine import Task


@pytest.mark.parametrize("species", swimmer_config.SPECIES)
def test_held_out_panel_covers_both_directions_and_hover(species):
    seeds = swim_gate.SEEDS
    assert not set(seeds).intersection(swimmer_config.EVAL_SEEDS)
    assert len(set(seeds)) == len(seeds) == 8
    assert sum(8001 <= seed <= 8999 for seed in seeds) == 4
    with Task(species, "recover").factory() as env:
        pushes = Counter()
        for seed in seeds:
            env.reset(seed=seed)
            assert env.push != 0
            pushes[env.push > 0] += 1
        assert pushes == {True: 4, False: 4}
    with Task(species, "locomote").factory() as env:
        directions = Counter()
        for seed in seeds:
            env.reset(seed=seed)
            directions["hover" if env.speed == 0 else "left" if env.turn > 0 else "right"] += 1
        assert directions == {"left": 3, "right": 3, "hover": 2}
    with Task(species, "follow_direction").factory() as env:
        directions = Counter()
        for seed in seeds:
            env.reset(seed=seed)
            directions[env.turn > 0, env.elevation > 0] += 1
        assert directions == {(left, climb): 2 for left in (False, True) for climb in (False, True)}


def _successful_pairs(seeds, *, task, archive, output):
    pairs = []
    with task.factory() as env:
        for seed in seeds:
            _, start = env.reset(seed=seed)
            trial = {
                "seed": seed,
                "decisions": round(horizon_s(task.behavior) / DECISION_S),
                "is_success": True,
                "physics_failure": False,
                "within_limits": True,
                "first_failure": None,
                "first_failure_s": None,
                "terminated": False,
                "truncated": True,
                **{key: value for key, value in start.items() if key.startswith("target_")},
                **task.command_metadata,
            }
            pairs.append({"kind": "policy", "seed": seed, "passed_both": True, "2ms": trial, "1ms": trial.copy()})
    return pairs


@pytest.fixture
def evaluate(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.zip"
    checkpoint.write_bytes(b"fixed policy")
    monkeypatch.setattr(swim_gate, "_evaluate_starts", _successful_pairs)

    def run(task):
        evidence = swim_gate.evaluate(task, checkpoint, tmp_path / "gate", workers=1)
        return json.loads(json.dumps(evidence, allow_nan=False))

    return run


@pytest.mark.parametrize("species", swimmer_config.SPECIES)
@pytest.mark.parametrize("behavior", swimmer_config.BEHAVIORS)
def test_pass_requires_the_complete_held_out_panel(evaluate, species, behavior):
    record = evaluate(Task(species, behavior))
    assert record["checkpoint_sha256"] == hashlib.sha256(b"fixed policy").hexdigest()
    assert record["species"] == species and record["embodiment"] == "anatomical"
    assert record["passed_both"] == record["trials"] == len(swim_gate.SEEDS)
    assert record["physics_failures"] == 0
    assert record["passed"] is True and swim_gate.passes(record, behavior)
    assert not swim_gate.passes(record, "recover" if behavior == "hold" else "hold")
    assert not swim_gate.passes({**record, "screen_only": True}, behavior)
    assert not swim_gate.passes({**record, "run_kind": "screen"}, behavior)
    assert not swim_gate.passes({**record, "passed": False}, behavior)
    assert not swim_gate.passes({**record, "gate_kind": "screen"}, behavior)
    assert not swim_gate.passes({**record, "checkpoint_sha256": ""}, behavior)
    assert not swim_gate.passes({**record, "physics_failures": False}, behavior)
    assert not swim_gate.passes({**record, "passed_1ms": 0}, behavior)
    assert not swim_gate.passes({**record, "seeds": list(swimmer_config.EVAL_SEEDS)}, behavior)
    assert not swim_gate.passes({**record, "pairs": record["pairs"][:-1]}, behavior)
    assert not swim_gate.passes({**record, "pairs": [record["pairs"][0]] * len(swim_gate.SEEDS)}, behavior)
    record["pairs"][0].pop("2ms")
    assert not swim_gate.passes(record, behavior)


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 9001},
        {"is_success": False},
        {"is_success": 1},
        {"physics_failure": True},
        {"within_limits": False},
        {"first_failure": "depth"},
        {"first_failure_s": 3.0},
        {"decisions": 3999},
        {"terminated": True},
        {"truncated": False},
        {"command_schema": "planar"},
        {"target_heading_deg": -1},
        {"target_speed_m_s": 0},
        {"target_elevation_deg": 0},
    ],
)
def test_a_single_bad_trial_invalidates_an_apparent_pass(evaluate, change):
    task = Task(behavior="follow_direction")
    record = evaluate(task)
    record["pairs"][2]["1ms"].update(change)
    assert not swim_gate.passes(record, task.behavior)


def test_moving_panels_must_cover_the_prescribed_commands(evaluate):
    station = evaluate(Task(behavior="recover"))
    assert not swim_gate.passes({**station, "behavior": "locomote"}, "locomote")
    cruise = evaluate(Task(behavior="locomote"))
    assert not swim_gate.passes({**cruise, "behavior": "recover"}, "recover")
    follow = evaluate(Task(behavior="follow_direction"))
    for pair in follow["pairs"]:
        for clock in ("2ms", "1ms"):
            pair[clock]["target_elevation_deg"] = abs(pair[clock]["target_elevation_deg"])
    assert not swim_gate.passes(follow, "follow_direction")
