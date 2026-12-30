"""End-to-end test of the command-line curriculum path.

Cleanup PR-A2 (docs/CLEANUP_PLAN_2026_09.md §4.5, decision D-D17) removes GCS
artifact upload from ``cli.py``, ``config.py``, ``train_base.train_curriculum``
and ``reporting/csv_output.py``.  Every other curriculum test replaces the
trainer (``test_train_base.py::TestTrainCurriculumWalksTheManifest`` mocks the
model, environments, callbacks, config writer, CSV writer and verdict writer;
``test_cli.py`` mocks ``train_curriculum`` itself), so nothing ran the path from
argv to artifacts.  These tests do: the real entry point,
``environments/shared/train.py --species <s> --embodiment <e> curriculum``, runs in a
subprocess with tiny budgets. They check the run's on-disk contract.

The Compsognathus robot's short Hold uses two seeds at all six headings.
An in-process child reuses that Hold and trains Recover and Locomote, with
the recovery controls and verdict stubbed because the 32-step smoke-test
horizon cannot reproduce a full calibrated push panel. Locomote fails its
real command gate at that horizon, so Follow Direction never trains.

The historical touch-duty hold also runs in process with its pre-D-D74
curriculum to exercise the overridden 32-step horizon (cleanup CU-10a).
The curriculum reads the horizon directly from the stage evaluator.  Until CU-10a the callback took it from the stage
TOML that ``CurriculumManager`` re-reads (1,000 steps), so no 32-step episode
reached the horizon, none supplied an unsupported duty, and the gate could
not pass.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from environments.shared.cli import _apply_overrides
from environments.shared.config import load_all_stages
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.curriculum.stance_heading_gate import HEADING_GRID_DEG, STANCE_HEADING_REPORT_JSON
from environments.shared.model_id import ModelId
from environments.shared.reporting import CSV_METRIC_COLUMNS
from environments.shared.result_bundle import sha256_file
from environments.shared.stage_manifest import load_stage_manifest, stage_dirname, stage_label
from environments.shared.tests.stance_v1_helpers import legacy_hold_curriculum
from environments.shared.train_base import (
    COMMAND_TRACKING_POST_TRAINING_JUDGED_BY,
    CURRICULUM_MANAGER_JUDGED_BY,
    RECOVERY_POST_TRAINING_JUDGED_BY,
    STANCE_HEADING_POST_TRAINING_JUDGED_BY,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_ID = ModelId("compsognathus_longipes", "robot")
SCRIPT = REPO_ROOT / "environments" / "shared" / "train.py"
LABEL = "cli-e2e"

# Two 32-step PPO rollouts and one evaluation per stage.
RUN_SHAPE = (
    "curriculum.timesteps=64",
    "env.max_episode_steps=32",
    "ppo.n_steps=32",
    "ppo.batch_size=32",
    "ppo.n_epochs=1",
)
# Leave at least a second after settling for the rolling load check at 50 Hz.
# Both seeds must be clean at all six headings (2/2 gives a 95% lower bound of 0.2236).
# The 1,000-step reward minimum would be unreachable at the shortened horizon.
SHORT_HOLD = (
    "hold.env.max_episode_steps=80",
    "hold.curriculum.settle_steps=16",
    "hold.curriculum.min_eval_episodes=2",
    "hold.curriculum.min_clean_hold_lcb=0.2",
    "hold.curriculum.min_avg_reward=-1000000000",
)
# The CLI flags, all real arguments of the `curriculum` subparser.
FLAGS = ("--n-envs", "1", "--seed", "0", "--eval-freq", "64", "--save-freq", "64", "--verbose", "0")

# ``-X importtime`` writes one stderr line for each module an ``import``
# statement (or ``__import__``) first loads; ``importlib.import_module`` is not
# logged. A GCS client module on it means the curriculum path reached
# cloud-upload code.
_GOOGLE_CLOUD_IMPORT = re.compile(r"^import time:.*\|\s+google\.cloud(\.|\s*$)")


def _argv(output_dir: Path, *extra: str, overrides: tuple[str, ...]) -> list[str]:
    return [
        str(SCRIPT),
        "--species",
        MODEL_ID.species,
        "--embodiment",
        MODEL_ID.embodiment,
        "curriculum",
        *FLAGS,
        "--label",
        LABEL,
        "--output-dir",
        str(output_dir),
        *extra,
        "--override",
        *overrides,
    ]


def _run_cli(output_dir: Path, *extra: str, overrides: tuple[str, ...] = RUN_SHAPE + SHORT_HOLD):
    """Run ``train.py --species <s> --embodiment <e> curriculum`` in a clean process."""
    env = dict(os.environ)
    # One thread per process to avoid oversubscribing the CI runner.
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-X", "importtime", *_argv(output_dir, *extra, overrides=overrides)]
    return subprocess.run(
        command, capture_output=True, text=True, cwd=output_dir.parent, env=env, timeout=900, check=False
    )


def _assert_succeeded(result: subprocess.CompletedProcess) -> None:
    assert result.returncode == 0, (
        f"exit {result.returncode}\n--- stdout\n{result.stdout[-4000:]}\n--- stderr\n{result.stderr[-8000:]}"
    )


def _assert_no_cloud_imports(result: subprocess.CompletedProcess) -> None:
    lines = result.stderr.splitlines()
    # The instrumentation works (otherwise the negative check below is vacuous).
    assert any(line.startswith("import time:") and "environments.shared.train_base" in line for line in lines)
    assert not [line for line in lines if _GOOGLE_CLOUD_IMPORT.search(line)]


def _expected_configs(*overrides: str) -> dict:
    """The stage configs the run judged under: the TOMLs with the same overrides applied."""
    configs = load_all_stages(MODEL_ID)
    _apply_overrides(configs, list(overrides), MODEL_ID)
    return configs


def _read(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def _rows(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "curriculum_results.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def _header(run_dir: Path) -> list[str]:
    with (run_dir / "curriculum_results.csv").open(newline="") as handle:
        return next(csv.reader(handle))


def _assert_checkpoints_record_the_run_seed(models: Path, run: dict[str, Any]) -> None:
    """Every SB3 archive a node saved records, in its JSON ``data`` member, the seed and environment count
    its ``stage_config.json`` run block records (decision D-D11): the model was built, or its warm start
    re-seeded, under the run's seed."""
    archives = sorted(models.glob("*.zip"))
    assert archives, models
    for archive in archives:
        with zipfile.ZipFile(archive) as opened:
            data = json.loads(opened.read("data"))
        assert (data["seed"], data["n_envs"]) == (run["seed"], run["n_envs"]), archive.name


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    """A short certified Hold for the handoff and reuse checks below."""
    run_dir = tmp_path_factory.mktemp("cli_curriculum") / "ladder"
    result = _run_cli(run_dir, "--target", "hold")
    return run_dir, result


def test_the_cli_curriculum_trains_and_records_the_requested_prefix(ladder):
    run_dir, result = ladder
    _assert_succeeded(result)
    _assert_no_cloud_imports(result)
    assert "Curriculum training complete!" in result.stderr
    # Each stage logs the same 30 episodes its one in-training evaluation ran.
    assert re.findall(r"Stage (\d+) terminations \((\d+) eps\)", result.stderr) == [("1", "30")]

    manifest = load_stage_manifest(MODEL_ID)
    chain = manifest.chain_for("hold")
    assert [entry.reference for entry in chain] == [1]
    configs = _expected_configs(*RUN_SHAPE, *SHORT_HOLD)

    # The run directory: one stage directory per advancing node, the run's
    # plant identity and the stage CSV; nothing reused, nothing else written.
    assert {path.name for path in run_dir.iterdir()} == {
        stage_dirname(MODEL_ID, entry.reference) for entry in chain
    } | {
        "plant_identity.json",
        "curriculum_results.csv",
    }
    assert (run_dir / "plant_identity.json").is_file()
    assert not (run_dir / "ancestors").exists()
    # The notebook writes collected_results.csv; this path never has
    # (docs/KNOWN_ISSUES.md, Post-training artifacts item 2: CLI curriculum parity).
    assert not (run_dir / "collected_results.csv").exists()

    for entry in chain:
        stage = entry.reference
        stage_dir = run_dir / stage_dirname(MODEL_ID, stage)
        label = stage_label(stage)
        models = stage_dir / "models"

        # Per-stage records.
        for name in ("stage_config.json", "plant_identity.json", "task_fingerprint.json", "evaluations.npz"):
            assert (stage_dir / name).is_file(), f"{stage_dir.name}/{name}"
        # metrics.json is the CLI `train` subcommand's panel record
        # (train(report_metrics=True)); train_curriculum never writes it
        # (docs/KNOWN_ISSUES.md, Post-training artifacts item 2: CLI curriculum parity).
        assert not (stage_dir / "metrics.json").exists()

        # The final pair and the evaluation-selected pairs.
        for stem in (f"{label}_final", "best_model"):
            assert (models / f"{stem}.zip").is_file(), f"{stage_dir.name}/models/{stem}.zip"
            assert (models / f"{stem}_vecnorm.pkl").is_file(), f"{stage_dir.name}/models/{stem}_vecnorm.pkl"

        # The verdict (D-A5), hash-bound to the handoff pair and to the gate
        # this run judged under (D-A22). Each stage selects its own pair, then
        # evaluates it on a separate panel (D-D61, D-D80).
        verdict = _read(stage_dir / "gate_verdict.json")
        assert ModelId.from_record(verdict) == MODEL_ID
        assert verdict["stage"] == stage and verdict["stage_id"] == entry.id
        cur_kwargs = configs[stage]["curriculum_kwargs"]
        assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(cur_kwargs))
        assert verdict["passed"] is True and verdict["failures"] == [], verdict["failures"]
        assert verdict["judged_by"] == STANCE_HEADING_POST_TRAINING_JUDGED_BY
        assert verdict["gate_kind"] == "hold_quality_heading/v1"
        assert verdict["gate"]["thresholds"]["min_avg_reward"] == -1_000_000_000
        report = _read(stage_dir / STANCE_HEADING_REPORT_JSON)
        assert report["horizon"] == 80 and report["settle_steps"] == 16
        assert report["seeds"] == [3042, 3043]
        assert [row["yaw_deg"] for row in report["headings"]] == list(HEADING_GRID_DEG)
        assert report["passed"] and report["result"]["n_clean_seeds"] == 2
        choice = _read(models / "handoff_choice.json")
        assert choice["plan"]["seeds"] == [2042, 2043]
        assert verdict["checkpoint"] == f"models/{choice['selected']}.zip"
        assert verdict["checkpoint_sha256"] == choice["checkpoint_sha256"]
        checkpoint = stage_dir / verdict["checkpoint"]
        normalization = stage_dir / verdict["normalization"]
        assert checkpoint.parent == models and checkpoint.name.endswith(".zip")
        assert verdict["checkpoint_sha256"] == sha256_file(checkpoint)
        assert verdict["normalization_sha256"] == sha256_file(normalization)
        assert verdict["task_sha256"] == _read(stage_dir / "task_fingerprint.json")["task_sha256"]

        # The stage config: the recipe, the run block and the lineage.
        recorded = _read(stage_dir / "stage_config.json")
        assert ModelId.from_record(recorded) == MODEL_ID and recorded["stage"] == stage
        assert recorded["algorithm"] == "PPO"
        run = recorded["run"]
        assert (run["seed"], run["n_envs"], run["timesteps"]) == (0, 1, 64)
        assert run["label"] == LABEL
        # D-D11, as train() does: the root's model is built under the run's seed, and its children, warm-started
        # from it in this run, record that seed too (the --trunk-from test, run at another seed than its trunk,
        # tells a re-seeded warm start from one that keeps its parent's seed); the node's duration recorded (D-A15).
        _assert_checkpoints_record_the_run_seed(models, run)
        assert math.isfinite(run["duration_seconds"]) and run["duration_seconds"] > 0
        assert run["hyperparameters_sha256"].startswith("sha256:")
        assert "parent_run_id" not in run  # nothing was reused from another run
        assert "load_path" not in run and "load_mode" not in run

    # curriculum_results.csv: one row per trained stage, through the shared
    # writer (reporting.csv_output.write_results_csv in append mode), so the
    # header is the sorted hyperparameter columns then CSV_METRIC_COLUMNS.
    rows = _rows(run_dir)
    assert [row["stage"] for row in rows] == ["1"]
    assert [row["stage_passed"] for row in rows] == ["True"]
    # The CSV records the time learn() took, a part of the node's recorded duration (to 0.1 s).
    for row, entry in zip(rows, chain):
        run = _read(run_dir / stage_dirname(MODEL_ID, entry.reference) / "stage_config.json")["run"]
        assert 0 <= float(row["training_duration_seconds"]) <= run["duration_seconds"] + 0.05
    assert {
        (row["species"], row["embodiment"], row["algorithm"], row["run_dir"], row["seed"], row["n_envs"])
        for row in rows
    } == {(MODEL_ID.species, MODEL_ID.embodiment, "PPO", run_dir.name, "0", "1")}
    assert {(row["plant_species"], row["plant_embodiment"]) for row in rows} == {
        (MODEL_ID.species, MODEL_ID.embodiment)
    }
    assert rows[0]["reward_threshold"] == "-1000000000"
    assert "stance_eval_episodes" not in rows[0]
    assert rows[0]["stance_required_seeds"] == rows[0]["stance_observed_seeds"] == "2"
    assert rows[0]["stance_heading_count"] == "6" and rows[0]["stance_policy_episodes"] == "12"
    assert rows[0]["stance_heading_clean_seeds"] == "2"
    assert float(rows[0]["stance_heading_clean_seed_lcb"]) >= 0.2
    header = _header(run_dir)
    assert header[-len(CSV_METRIC_COLUMNS) :] == CSV_METRIC_COLUMNS
    assert header[: -len(CSV_METRIC_COLUMNS)] == sorted(header[: -len(CSV_METRIC_COLUMNS)])


def test_a_cli_run_serves_as_the_next_runs_trunk(ladder, monkeypatch):
    """Reuse the certified Hold and exercise both warm starts with real PPO checkpoints."""
    from environments.shared import train, train_base

    trunk, trunk_result = ladder
    _assert_succeeded(trunk_result)
    run_dir = trunk.parent / "child"
    argv = _argv(run_dir, "--trunk-from", str(trunk), "--seed", "1", overrides=RUN_SHAPE + SHORT_HOLD)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train_base, "_prepare_recovery_gate", lambda *a, **kw: None)
    monkeypatch.setattr(
        train_base, "_post_training_recovery_verdict", lambda *a, **kw: (True, [], {"stage": "recover"})
    )
    train._main()

    assert {path.name for path in run_dir.iterdir()} == {
        "ancestors",
        "02_recover",
        "03_locomote",
        "plant_identity.json",
        "curriculum_results.csv",
    }
    assert sorted(path.name for path in (run_dir / "ancestors").iterdir()) == ["hold"]
    ancestor = run_dir / "ancestors" / "hold"
    assert (ancestor / "ancestor.json").is_file() and (ancestor / "gate_verdict.json").is_file()
    assert not list(ancestor.glob("*.zip"))

    parent_dir = trunk / stage_dirname(MODEL_ID, 1)
    parent_verdict = _read(parent_dir / "gate_verdict.json")
    for stage in ("recover", 2):
        stage_dir = run_dir / stage_dirname(MODEL_ID, stage)
        run = _read(stage_dir / "stage_config.json")["run"]
        assert run["seed"] == 1
        assert Path(run["load_path"]) == parent_dir / parent_verdict["checkpoint"]
        assert run["load_mode"] == "initialize_next_stage"
        assert run["parent_checkpoint_sha256"] == parent_verdict["checkpoint_sha256"]
        assert run["parent_task_sha256"] == parent_verdict["task_sha256"]
        assert run.get("parent_run_id") == (trunk.name if stage == "recover" else None)
        _assert_checkpoints_record_the_run_seed(stage_dir / "models", run)
        verdict = _read(stage_dir / "gate_verdict.json")
        if stage == "recover":
            assert verdict["passed"] and verdict["judged_by"] == RECOVERY_POST_TRAINING_JUDGED_BY
        else:
            assert verdict["passed"] is False and verdict["failures"]
            assert verdict["judged_by"] == COMMAND_TRACKING_POST_TRAINING_JUDGED_BY
            assert verdict["gate_kind"] == "command_tracking/v1"
            assert (stage_dir / "command_tracking_report.json").is_file()
            choice = _read(stage_dir / "models" / "handoff_choice.json")
            assert verdict["checkpoint_sha256"] == choice["checkpoint_sha256"]
        parent_dir, parent_verdict = stage_dir, verdict

    assert [(row["stage"], row["stage_passed"]) for row in _rows(run_dir)] == [("recover", "True"), ("2", "False")]


def test_a_failed_gate_stops_the_cli_curriculum_after_recording_it(tmp_path):
    run_dir = tmp_path / "stopped"
    closed_stance = RUN_SHAPE + SHORT_HOLD + ("hold.curriculum.min_avg_reward=1000000000",)
    result = _run_cli(run_dir, overrides=closed_stance)
    # The run itself succeeds: the failure is recorded, not raised.
    _assert_succeeded(result)
    _assert_no_cloud_imports(result)
    assert "Stopping curriculum" in result.stderr

    stance_dir = stage_dirname(MODEL_ID, 1)
    assert {path.name for path in run_dir.iterdir()} == {stance_dir, "plant_identity.json", "curriculum_results.csv"}
    verdict = _read(run_dir / stance_dir / "gate_verdict.json")
    assert verdict["passed"] is False and verdict["failures"]
    assert verdict["gate"]["thresholds"]["min_avg_reward"] == 1_000_000_000
    # The pair is still saved and hash-bound, so the node can be re-judged.
    assert verdict["checkpoint_sha256"] == sha256_file(run_dir / stance_dir / verdict["checkpoint"])
    assert [(row["stage"], row["stage_passed"]) for row in _rows(run_dir)] == [("1", "False")]


def test_the_cli_curriculum_judges_a_legacy_stance_gate_at_the_overridden_horizon(tmp_path, monkeypatch):
    """CU-10a. Under hold_quality/v1 the callback must judge the 32-step episodes at the overridden horizon."""
    from environments.shared import config, train

    # The real entry point, using the robot's pre-D-D74 gate. Keep its 40-episode
    # panel and touch-duty criteria, changing only the horizon-dependent values
    # and the number of consecutive passes needed for the short run.
    def historical_configs(model_id):
        configs = load_all_stages(model_id)
        configs[1]["curriculum_kwargs"] = legacy_hold_curriculum(model_id)
        return configs

    run_dir = tmp_path / "hold"
    overrides = RUN_SHAPE + (
        "hold.curriculum.settle_steps=6",
        "hold.curriculum.min_avg_reward=-1000000000",
        "hold.curriculum.required_consecutive=1",
    )
    monkeypatch.setattr(config, "load_all_stages", historical_configs)
    monkeypatch.setattr(sys, "argv", _argv(run_dir, "--target", "hold", overrides=overrides))
    train._main()

    stance_dir = run_dir / stage_dirname(MODEL_ID, 1)
    assert {path.name for path in run_dir.iterdir()} == {
        stance_dir.name,
        "plant_identity.json",
        "curriculum_results.csv",
    }
    configs = historical_configs(MODEL_ID)
    assert configs[1]["env_kwargs"]["max_episode_steps"] > 32
    _apply_overrides(configs, list(overrides), MODEL_ID)
    assert configs[1]["env_kwargs"]["max_episode_steps"] == 32
    cur_kwargs = configs[1]["curriculum_kwargs"]

    verdict = _read(stance_dir / "gate_verdict.json")
    assert verdict["passed"] is True and verdict["failures"] == [], verdict["failures"]
    assert ModelId.from_record(verdict) == MODEL_ID
    assert verdict["stage"] == 1 and verdict["stage_id"] == "hold"
    assert verdict["judged_by"] == CURRICULUM_MANAGER_JUDGED_BY
    assert verdict["gate_kind"] == "hold_quality/v1"
    assert verdict["gate_sha256"] == gate_config_sha256(gate_config_view(cur_kwargs))
    thresholds = verdict["gate"]["thresholds"]
    assert thresholds["settle_steps"] == 6
    legacy = legacy_hold_curriculum(MODEL_ID)
    for key in ("min_full_horizon_fraction", "max_unsupported_duty", "max_unsupported_duty_ucb", "min_eval_episodes"):
        assert thresholds[key] == legacy[key], key
    assert verdict["checkpoint_sha256"] == sha256_file(stance_dir / verdict["checkpoint"])
    assert verdict["task_sha256"] == _read(stance_dir / "task_fingerprint.json")["task_sha256"]
    assert [(row["stage"], row["stage_passed"]) for row in _rows(run_dir)] == [("1", "True")]
