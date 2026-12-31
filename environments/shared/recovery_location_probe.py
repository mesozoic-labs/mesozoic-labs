"""Post-verdict Recover comparison. Only the application point varies within a seed.

The selected controller, normalization, environment and judge are those of the
measured policy. The additional resets and their outputs are diagnostic only.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .constants import HANDOFF_SELECTION_SEED_START
from .file_io import atomic_write_csv, atomic_write_json, atomic_write_text, read_json_object, sha256_file
from .gait.stance_track import yaw_pitch_roll
from .heading_observation import root_quaternion
from .model_id import ModelId
from .recovery_evaluation import RecoveryBinding, roll_recovery_panel
from .rng_guard import GlobalRngGuard
from .run_layout import (
    DEFAULT_PROVENANCE_NAME,
    GATE_RESOLUTION_FILENAME,
    RECOVERY_PANEL_CSV,
    RunLayout,
    StageLayout,
    stage_file,
)
from .seed_plan import RECOVERY_REFERENCE_SEEDS, eval_env_seed, paired_panel_seeds

logger = logging.getLogger(__name__)
EPISODES = "recovery_location_episodes.csv"
EVENTS = "recovery_location_events.csv"
MANIFEST = "recovery_location_probe.json"
REPORT = "recovery_location_report.txt"
Row = dict[str, Any]


def _seeds(stage: Path, resolution: Row, selection_start: int = HANDOFF_SELECTION_SEED_START) -> range:
    """Reserve eight fresh resets, including when a run uses a custom panel."""
    from .result_bundle import load_provenance

    certification, selection = paired_panel_seeds(
        resolution["null_manifest"]["zero_action"]["n_episodes"],
        resolution["decision_procedure"]["panel_seed_start"],
        selection_start,
    )
    reserved = set(RECOVERY_REFERENCE_SEEDS)
    run = RunLayout.for_stage(stage.resolve()).run_dir
    if (run / DEFAULT_PROVENANCE_NAME).is_file():
        provenance = load_provenance(run)
        roles = provenance["seed_roles"]
        reserved.update(roles.values())
        reserved.add(eval_env_seed(roles["training"]))
        reserved.update(range(roles["training"], roles["training"] + (provenance["parallel_envs"] or 1)))
    start = 14042
    while any(seed in certification or seed in selection or seed in reserved for seed in range(start, start + 8)):
        start += 8
    return range(start, start + 8)


class _LocatedEpisode:
    """Feed the existing panel runner one instrumented reset, forwarding its recorder to the real env."""

    def __init__(self, env: Any, location: str):
        self.env = env
        self.location = location
        self.origins: list[np.ndarray] = []
        self.torques: list[np.ndarray] = []

    def __getattr__(self, key: str) -> Any:
        return getattr(self.env, key)

    def reset(self, *, seed: int) -> Any:
        from .recovery_locations import LocationPush

        result = self.env.reset(seed=seed)
        self.push = LocationPush(self.env, self.location)
        self.initial = np.concatenate((self.data.qpos, self.data.qvel))
        self.quats = [root_quaternion(self.data.qpos)]
        return result

    def step(self, action: np.ndarray) -> Any:
        result = self.push.step(action)
        self.quats.append(root_quaternion(self.data.qpos))
        self.origins.append(self.push.origin_m.copy())
        self.torques.append(self.push.torque_nm.copy())
        return result

    def measurements(self, episode: Row, events: Sequence[Row]) -> None:
        # Pose 0 is the reset. Pose k precedes the force sample on control interval k.
        angles = np.degrees(np.unwrap(yaw_pitch_roll(np.asarray(self.quats)), axis=0))
        torque = np.linalg.norm(self.torques, axis=1)

        def peaks(start: int, stop: int) -> Row:
            peak = np.max(np.abs(angles[start + 1 : stop + 1] - angles[start]), axis=0)
            return dict(
                peak_abs_yaw_deg=peak[0],
                peak_abs_pitch_deg=peak[1],
                peak_abs_roll_deg=peak[2],
                peak_torque_nm=torque[start:stop].max(),
            )

        episode.update(peaks(0, len(torque)))
        for row in events:
            start = row["start_step"]
            if row["delivered"]:
                row.update(peaks(start, row["motion_end_step"]))
                for i, axis in enumerate("xyz"):
                    row[f"force_origin_{axis}_m"] = self.origins[start][i]
                    row[f"torque_{axis}_nm"] = self.torques[start][i]
            else:
                for key in ("peak_abs_yaw_deg", "peak_abs_pitch_deg", "peak_abs_roll_deg", "peak_torque_nm"):
                    row[key] = None
                for axis in "xyz":
                    row[f"force_origin_{axis}_m"] = row[f"torque_{axis}_nm"] = None


def roll_location_panel(
    env: Any,
    predict: Callable[[Any], np.ndarray],
    *,
    model_id: ModelId,
    seeds: Sequence[int],
    t_recover_steps: int,
    dwell_steps: int,
    safe_set: dict[str, float],
    height_reference: float | None,
) -> tuple[list[Row], list[Row]]:
    """Apply the same pulses at three locations. Keep even the shoves never reached after a fall."""
    from .recovery_locations import LOCATIONS

    episodes: list[Row] = []
    events: list[Row] = []
    for number, seed in enumerate(seeds, 1):
        baseline = None
        for location in LOCATIONS:
            # The standard panel recorder reads the nominal body weight before reset.
            # Otherwise the previous randomized mass would scale this trial's floor loads.
            env.unwrapped._restore_episode_physics()
            trial = _LocatedEpisode(env, location)
            panel = roll_recovery_panel(
                trial,
                predict,
                controller_id="location_probe",
                episodes=1,
                seed=seed,
                t_recover_steps=t_recover_steps,
                dwell_steps=dwell_steps,
                safe_set=safe_set,
                height_reference=height_reference,
                telemetry_model=model_id,
            )
            schedule = [
                tuple(row[k] for k in ("start_step", "end_step", "direction_x", "direction_y", "force_n"))
                for row in panel.telemetry
            ]
            if not schedule:
                raise ValueError("Recover location comparison needs scheduled pushes")
            if baseline is None:
                baseline = trial.initial, schedule
            elif not np.array_equal(trial.initial, baseline[0]) or schedule != baseline[1]:
                raise ValueError(f"Unmatched Recover reset or schedule for seed {seed}")
            common = dict(
                episode=number,
                location=location,
                body_name=trial.push.body_name,
                diagnostic_only=True,
                **{f"offset_{axis}_m": value for axis, value in zip("xyz", trial.push.offset_m, strict=True)},
            )
            episode = {**asdict(panel.episodes[0]), **common}
            shoves = [{**row, **common} for row in panel.telemetry]
            trial.measurements(episode, shoves)
            episodes.append(episode)
            events.extend(shoves)
    return episodes, events


def _save(stage: Path, model_id: ModelId, binding: RecoveryBinding, episodes: list[Row], events: list[Row]) -> None:
    # Publish the manifest last. Partial writes or a replaced policy panel cannot yield a comparison.
    hashes = {name: sha256_file(stage_file(stage, name)) for name in (RECOVERY_PANEL_CSV, GATE_RESOLUTION_FILENAME)}
    identity = asdict(binding)
    for name, rows in ((EPISODES, episodes), (EVENTS, events)):
        path = stage_file(stage, name)
        atomic_write_csv(path, [*rows[0], *identity], ({**row, **identity} for row in rows))
        hashes[name] = sha256_file(path)
    atomic_write_json(
        stage_file(stage, MANIFEST),
        {
            "diagnostic_only": True,
            **model_id.record(),
            **identity,
            "body_name": episodes[0]["body_name"],
            "seeds": sorted({row["panel_seed"] for row in episodes}),
            "offsets_local_m": {
                row["location"]: [float(row[f"offset_{axis}_m"]) for axis in "xyz"] for row in episodes
            },
            "sha256": hashes,
        },
    )


def load_probe(stage: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]] | None:
    """Read a complete comparison, without loading a policy, a simulator or a plotter."""

    def read_rows(name: str) -> list[dict[str, str]]:
        with stage_file(stage, name).open(newline="", encoding="utf-8") as csv_file:
            return list(csv.DictReader(csv_file))

    try:
        path = stage_file(stage, MANIFEST)
        if not path.is_file():
            return None
        meta = read_json_object(path)
        if meta is None:
            raise ValueError(f"Unreadable or invalid location manifest ({path})")
        for name in (RECOVERY_PANEL_CSV, GATE_RESOLUTION_FILENAME, EPISODES, EVENTS):
            if meta["sha256"][name] != sha256_file(stage_file(stage, name)):
                raise ValueError(f"Stale or incomplete location comparison ({name})")
        return read_rows(EPISODES), read_rows(EVENTS)
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        logger.warning("Skipping incomplete push location diagnostics in %s", stage, exc_info=True)
        return None


def example_seed(stage: Path, checkpoint: str, normalization: str) -> int | None:
    """Choose one matched trio, preferring the first seed whose episode outcomes differ."""
    panel = load_probe(stage)
    if panel is None:
        return None
    episodes, _ = panel
    if not episodes or (episodes[0]["checkpoint_sha256"], episodes[0]["normalization_sha256"]) != (
        sha256_file(checkpoint),
        sha256_file(normalization),
    ):
        return None
    fallback = None
    for seed in sorted({int(row["panel_seed"]) for row in episodes}):
        rows = [row for row in episodes if int(row["panel_seed"]) == seed]
        if all(int(row["n_pushes"]) for row in rows):
            if len({row["success"] for row in rows}) > 1:
                return seed
            if fallback is None:
                fallback = seed
    return fallback


def _measure(stage: Path, model_id: ModelId, algorithm: str) -> None:
    from .config import build_env
    from .curriculum.checkpoints import recorded_handoff_choice, select_handoff_checkpoint
    from .harnesses.freeze_recovery_gate import _validated_recovery_resolution, policy_controller

    models = StageLayout(stage).checkpoints
    choice, problem = recorded_handoff_choice(models)
    if problem:
        raise ValueError(problem)
    selection_start = choice["selection_seed_start"] if choice else HANDOFF_SELECTION_SEED_START
    handoff = select_handoff_checkpoint(models)
    if handoff is None:
        raise ValueError("Missing selected Recover checkpoint pair")
    checkpoint, stats = f"{handoff[1]}.zip", handoff[2]
    resolution, calibration = _validated_recovery_resolution(stage, model_id, "recover", selection_start)
    binding = RecoveryBinding.from_resolution(
        resolution, checkpoint_sha256=sha256_file(checkpoint), normalization_sha256=sha256_file(stats)
    )
    with stage_file(stage, RECOVERY_PANEL_CSV).open(newline="", encoding="utf-8") as csv_file:
        measured = list(csv.DictReader(csv_file))
    if not measured or any(row[key] != value for key, value in asdict(binding).items() for row in measured):
        raise ValueError("Recover policy panel and location diagnostics would use different checkpoints or judges")

    seeds = _seeds(stage, resolution, selection_start)
    logger.info("Comparing three Recover push locations on %d matched seeds", len(seeds))
    with build_env(model_id, "recover") as env:
        predict = policy_controller(
            checkpoint,
            stats,
            action_space=env.action_space,
            algorithm=algorithm,
            expected_model_id=model_id,
            expected_stage="recover",
        )
        episodes, events = roll_location_panel(
            env,
            predict,
            model_id=model_id,
            seeds=seeds,
            t_recover_steps=calibration.thresholds.t_recover_steps,
            dwell_steps=calibration.thresholds.dwell_steps,
            safe_set=calibration.safe_set,
            height_reference=calibration.height_reference_m,
        )
    _save(stage, model_id, binding, episodes, events)


def run_location_probe(stage: Path, model_id: ModelId, algorithm: str, *, measured: bool = True) -> None:
    """Best effort after judgement. Leave subsequent training's random streams untouched."""
    try:
        for name in (MANIFEST, REPORT, EPISODES, EVENTS):
            stage_file(stage, name).unlink(missing_ok=True)
        if not measured:
            return
        # Loading Stable-Baselines3 for the first time can itself draw from random.
        with GlobalRngGuard():
            from .reporting import location_report

            _measure(stage, model_id, algorithm)
            lines = location_report.summary_lines(stage)
            if lines:
                atomic_write_text(stage_file(stage, REPORT), "\n".join(lines))
    except Exception:
        logger.warning("Could not compare Recover push locations. The recorded verdict is unchanged.", exc_info=True)
