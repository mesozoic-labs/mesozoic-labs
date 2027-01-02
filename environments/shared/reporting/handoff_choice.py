"""The handoff a stage chooses by its gated statistic, never by reward (decisions D-D61, D-D80).

Training saves up to three checkpoints a stage could hand on: the
risk-adjusted ``robust_best_model``, SB3's mean-reward ``best_model`` and the
final pair, the first two ranked on the in-training evaluation's reward.  The
reward is not what a stage's gate certifies, so a stage whose gate is judged
after training on a panel of its own chooses among them by that gate's
statistic instead:

* ``command_tracking/v1`` (locomote and follow direction):
  ``command_tracking_report.choose_command_handoff``;
* ``hold_quality_heading/v1`` (the six-heading hold certificate, D-D80):
  :func:`choose_stance_heading_handoff`;
* ``recover_quality/v1`` (the pushed recovery panel, D-D80):
  :func:`choose_recovery_handoff`.

Each complete candidate (:func:`handoff_candidates`) is rolled on a SELECTION
panel planned from ``constants.HANDOFF_SELECTION_SEED_START`` (2042), the
certification panel's size, whose seeds are checked disjoint from the
certification panel's, judged by the gate and ranked by the kind's
selection key (``command_tracking_gate.handoff_selection_key``,
``stance_heading_gate.handoff_selection_key``, :func:`recovery_selection_key`:
passed first, then the certifying bound). Biped Hold stages that price actuator
work break ties with the selection panel's survival and motion measurements.
The read-only stability preview requires a complete selection panel
even for one pair and never replaces the stage's choice.
Remaining ties keep the candidate order. The hold
and recover choosers roll candidates that are one policy once
(``robust_best_model`` and ``best_model`` are often the same checkpoint, saved
twice) and choose without a panel when every candidate is one policy; the
command chooser rolls each candidate.  The choice is written to
``handoff_choice.json`` beside the checkpoints (``curriculum.checkpoints.write_handoff_choice``),
which ``select_handoff_checkpoint`` honours, so every reader of the handoff
follows it; the chosen pair is then certified on the certification panel,
whose draws played no part in the choice.  Choosing and certifying on one
panel would certify the best of three draws on the same seeds.

The judge (``reporting.gates``) refuses a stage of these kinds whose choice is
absent, was made under another gate, task or (recover) frozen resolution,
names another pair than the handoff, no longer ranks exactly the stage's
pairs, or was made on seeds the certificate shares.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..constants import HANDOFF_SELECTION_SEED_START, PUBLICATION_SEED_START
from ..curriculum.checkpoints import REWARD_HANDOFF_NAMES
from ..curriculum.checkpoints import handoff_candidates as handoff_candidates
from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from ..curriculum.recovery_gate import RECOVERY_GATE_KIND
from ..curriculum.stance_heading_gate import STANCE_HEADING_GATE_KIND
from ..model_id import ModelId
from .formatting import json_safe_metrics

logger = logging.getLogger(__name__)

#: The reward-chosen handoff names a choice considers, in ``select_handoff_checkpoint``'s order; the stage's
#: final pair follows them.
HANDOFF_CANDIDATE_NAMES: tuple[str, ...] = REWARD_HANDOFF_NAMES
#: The gate kinds whose stage hands on the checkpoint its gated statistic chooses (D-D61, D-D80).
HANDOFF_CHOICE_GATE_KINDS: frozenset[str] = frozenset(
    {COMMAND_TRACKING_GATE_KIND, STANCE_HEADING_GATE_KIND, RECOVERY_GATE_KIND}
)
#: The chooser each kind's judge names when a stage has no valid choice.
CHOOSER_NAMES: dict[str, str] = {
    COMMAND_TRACKING_GATE_KIND: "reporting.command_tracking_report.choose_command_handoff",
    STANCE_HEADING_GATE_KIND: "reporting.handoff_choice.choose_stance_heading_handoff",
    RECOVERY_GATE_KIND: "reporting.handoff_choice.choose_recovery_handoff",
}


#: The note of a choice among a single distinct pair, which is chosen without rolling a selection panel.
ONLY_PAIR_NOTE = "the stage's only distinct candidate pair: chosen without a selection panel"


class HandoffChoiceError(RuntimeError):
    """No handoff can be chosen for a reason the caller should see (an ``Exception``, never a SystemExit)."""


def shared_panel_seeds(selection: Sequence[Any], certification: Sequence[Any]) -> list[int]:
    """The seeds a handoff choice's selection panel and a certification panel share, ascending (empty: disjoint)."""
    return sorted(set(int(seed) for seed in selection) & set(int(seed) for seed in certification))


def _pair_record(model_path: str | None, vecnorm_path: str | None) -> dict[str, Any]:
    from ..result_bundle import sha256_file

    return {
        "checkpoint": None if model_path is None else Path(model_path).name,
        "checkpoint_sha256": None if model_path is None else sha256_file(model_path),
        "normalization_sha256": None if vecnorm_path is None else sha256_file(vecnorm_path),
    }


def _pair_content(model_path: "str | Path", vecnorm_path: "str | Path") -> str:
    """A digest of what a pair IS: each archive member's name and bytes, then the normalizer's bytes.

    Two saves of one policy are one pair whatever their file digests say: SB3
    stamps each archive member with the time it was written (2-second DOS
    resolution), so ``robust_best_model.zip`` and ``best_model.zip`` saved
    from one evaluation a few seconds apart differ as files while every member
    is identical.  A file that is not a zip archive is read whole.  Used only
    to roll one pair once; the record keeps the files' own digests.
    """
    import hashlib
    import zipfile

    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(model_path) as archive:
            for name in sorted(archive.namelist()):
                digest.update(name.encode("utf-8") + b"\0")
                digest.update(hashlib.sha256(archive.read(name)).digest())
    except zipfile.BadZipFile:
        digest.update(b"file\0" + Path(model_path).read_bytes())
    digest.update(b"\0normalization\0" + Path(vecnorm_path).read_bytes())
    return digest.hexdigest()


def _rank(
    candidates: Sequence[tuple[str, str, str]],
    score: Callable[[str, str, str], tuple[dict[str, Any], tuple[float, ...]]],
    *,
    stage: "int | str",
    deduplicate: bool,
    require_scores: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], tuple[float, ...]]:
    """Return every candidate's record, the winner and its ranking key.

    Each score contains the candidate's measurements and a key. The first
    candidate wins a tie. Record scoring errors and rank them last. Raise
    :class:`HandoffChoiceError` if scoring fails for every candidate.

    Command tracking scores every named pair. Hold and recovery set
    *deduplicate* to share scores for identical archives and normalizers
    (see :func:`_pair_content`). Duplicate records name the first candidate
    in ``same_pair_as``. Unless *require_scores* is set, a single distinct
    pair wins without a selection panel and carries :data:`ONLY_PAIR_NOTE`.
    With *require_scores*, a scoring error prevents any new choice.
    """
    entries = [{"name": name, **_pair_record(f"{stem}.zip", vecnorm)} for name, stem, vecnorm in candidates]
    # Candidate names are unique. Only group them by file contents when
    # the gate allows reusing a score.
    pairs = [_pair_content(f"{stem}.zip", vecnorm) if deduplicate else name for name, stem, vecnorm in candidates]
    if deduplicate and not require_scores and len(set(pairs)) == 1:
        for index, entry in enumerate(entries):
            entry.update(passed=None, key=None, note=ONLY_PAIR_NOTE)
            if index:
                entry["same_pair_as"] = entries[0]["name"]
        return entries, entries[0], ()
    keys: list[tuple[float, ...]] = []
    by_pair: dict[str, tuple[str, dict[str, Any], tuple[float, ...]]] = {}
    for (name, stem, vecnorm), entry, pair in zip(candidates, entries, pairs, strict=True):
        if pair in by_pair:
            first, fields, key = by_pair[pair]
            entry.update(fields, same_pair_as=first)
        else:
            try:
                fields, key = score(name, stem, vecnorm)
            except Exception as exc:
                if require_scores:
                    raise HandoffChoiceError(f"stage {stage}: incomplete selection evidence for {name}: {exc}") from exc
                logger.warning(
                    "Handoff choice for stage %s: candidate %s could not be scored", stage, name, exc_info=True
                )
                fields, key = {"passed": False, "key": None, "error": f"{type(exc).__name__}: {exc}"}, (-math.inf,)
            by_pair[pair] = (name, fields, key)
            entry.update(fields)
        keys.append(key)
    if all(entry.get("key") is None for entry in entries):
        raise HandoffChoiceError(
            f"stage {stage}: no candidate's selection panel could be rolled ("
            + "; ".join(f"{entry['name']}: {entry.get('error')}" for entry in entries)
            + "), so no handoff is chosen"
        )
    # max keeps the first candidate on a tie.
    best = max(range(len(keys)), key=keys.__getitem__)
    return entries, entries[best], keys[best]


def _record_choice(
    model_dir: "str | Path",
    *,
    model_id: ModelId,
    stage: "int | str",
    stage_config: Mapping[str, Any],
    kind: str,
    rule: str,
    seed_start: int,
    plan: Mapping[str, Any],
    scored: list[dict[str, Any]],
    winner: Mapping[str, Any],
    best_key: tuple[float, ...],
    extra: "Mapping[str, Any] | None" = None,
    preview: bool = False,
) -> dict[str, Any]:
    """Write a standard choice or return a diagnostic that cannot serve as a handoff."""
    from ..curriculum.checkpoints import HANDOFF_CHOICE_SCHEMA, handoff_choice_candidates_problem, write_handoff_choice
    from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
    from ..task_fingerprint import stage_task_fingerprint

    curriculum = stage_config["curriculum_kwargs"]
    record = {
        "schema": "mesozoic.hold-stability-preview/v2" if preview else HANDOFF_CHOICE_SCHEMA,
        **model_id.record(),
        "stage": stage,
        "gate_kind": kind,
        "gate_sha256": gate_config_sha256(gate_config_view(curriculum)),
        "rule": rule,
        "selection_seed_start": int(seed_start),
        "plan": dict(plan),
        **dict(extra or {}),
        "task_sha256": stage_task_fingerprint(model_id, stage, env_kwargs=dict(stage_config["env_kwargs"]))[
            "task_sha256"
        ],
        "selected": winner["name"],
        "checkpoint_sha256": winner["checkpoint_sha256"],
        "normalization_sha256": winner["normalization_sha256"],
        "candidates": scored,
    }
    serialized = dict(json_safe_metrics(record))
    if preview:
        problem = handoff_choice_candidates_problem(serialized, model_dir)
        if problem is not None:
            raise HandoffChoiceError(f"invalid handoff preview: {problem}")
        return serialized
    write_handoff_choice(model_dir, serialized)
    logger.info(
        "Handoff chosen by the gated statistic for stage %s: %s (%s; key %s) among %s",
        stage,
        winner["name"],
        rule,
        list(best_key),
        ", ".join(entry["name"] for entry in scored),
    )
    # Command callers receive the raw ranking key (including -inf for an
    # unmeasured family). Hold and recovery return the on-disk representation.
    return record if kind == COMMAND_TRACKING_GATE_KIND else serialized


# ── the six-heading hold certificate ─────────────────────────────────────────


_QUIET_HOLD_METRICS = ("hold_work_j", "action_oscillation_rms", "max_foot_slide_m", "window_path_length_m")


def _quiet_hold_tiebreak(report: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[float, ...]]:
    """Use the policy's full-length selection episodes only, never the statue or certification draws.

    First prefer more survivors so falling early cannot improve a tie by
    shortening the work and travel windows. An incomplete measurement for
    any survivor ranks behind a complete reading for that metric.
    """
    rows = [row for heading in report["headings"] for row in heading["episode_evidence"] if row["reached_horizon"]]
    medians: dict[str, float | None] = {}
    for metric in _QUIET_HOLD_METRICS:
        values: list[float] = []
        for row in rows:
            value = row.get(metric) if metric == "max_foot_slide_m" else (row.get("biped_hold") or {}).get(metric)
            if value is None or not math.isfinite(value) or value < 0:
                break
            values.append(float(value))
        medians[metric] = statistics.median(values) if values and len(values) == len(rows) else None
    key = (float(len(rows)), *(-value if value is not None else -math.inf for value in medians.values()))
    return {"full_horizon_episodes": len(rows), "medians": medians}, key


_STABILITY_P95 = ("window_path_length_m", "total_loaded_slip_m", "hold_loaded_slip_m")
_STABILITY_MEDIANS = ("hold_work_j", "action_oscillation_rms")
_STABILITY_MEANS = (*_STABILITY_MEDIANS, "window_path_length_m")
_MIN_HOLD_REDUCTION = 0.10
_MAX_MEAN_INCREASE = 0.10


def hold_stability_tiebreak(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], tuple[float, ...]]:
    """Summarize a single policy and order eligible alternatives by sustained Hold.

    Survival precedes movement. Compare nearest-rank p95 loaded travel after
    settling first, then full travel, root path, and typical effort. Keep the
    original movement sum for single-pair diagnostics. The preview checks
    eligibility separately against a fixed production choice.
    """
    if not rows or any(type(row.get("reached_horizon")) is not bool for row in rows):
        raise HandoffChoiceError("expected a nonempty policy panel with boolean reached_horizon flags")
    full = [row for row in rows if row["reached_horizon"]]
    if not full:
        # All falls. The gate will reject this pair, with no movement statistic to compare.
        return {"full_horizon_episodes": 0}, (0.0,)

    def values(metric: str) -> list[float]:
        result = []
        for row in full:
            value = row.get(metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise HandoffChoiceError(f"missing or invalid {metric} on a full selection episode")
            result.append(float(value))
        return result

    index = math.ceil(0.95 * len(full)) - 1
    samples = {metric: values(metric) for metric in (*_STABILITY_P95, *_STABILITY_MEDIANS)}
    p95 = {metric: sorted(samples[metric])[index] for metric in _STABILITY_P95}
    medians = {metric: statistics.median(samples[metric]) for metric in _STABILITY_MEDIANS}
    means = {metric: statistics.fmean(samples[metric]) for metric in _STABILITY_MEANS}
    stats = {
        "full_horizon_episodes": len(full),
        "p95": p95,
        "movement_m": p95["window_path_length_m"] + p95["total_loaded_slip_m"],
        "medians": medians,
        "means": means,
    }
    key = (
        float(len(full)),
        -p95["hold_loaded_slip_m"],
        -p95["total_loaded_slip_m"],
        -p95["window_path_length_m"],
        *(-v for v in medians.values()),
    )
    return stats, key


def _stability_failures(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> list[str]:
    """Compare matched survivors in SI units. Zero baselines need no division."""
    failures = []
    hold = candidate["p95"]["hold_loaded_slip_m"]
    baseline = reference["p95"]["hold_loaded_slip_m"]
    if hold >= baseline or hold > (1 - _MIN_HOLD_REDUCTION) * baseline:
        failures.append("hold_loaded_slip_m")
    if candidate["p95"]["total_loaded_slip_m"] > reference["p95"]["total_loaded_slip_m"]:
        failures.append("total_loaded_slip_m")
    for metric in _STABILITY_MEANS:
        if candidate["means"][metric] > (1 + _MAX_MEAN_INCREASE) * reference["means"][metric]:
            failures.append(metric)
    return failures


def _guarded_preview(
    scored: list[dict[str, Any]],
    reference: Mapping[str, Any],
    survival: Mapping[str, tuple[bool, ...]],
    motion: Mapping[str, tuple[float, ...]],
) -> dict[str, Any]:
    """Keep the production winner eligible. Never chain allowances between challengers.

    The production key starts with the gate statistics and survival count.
    Only compare movement when the same ordered heading/reset cells survived.
    Store eligibility in the ranking key so readers can reproduce the winner.
    """
    baseline = reference["name"]
    gate = reference["key"][:4]
    for entry in scored:
        name = entry.get("same_pair_as", entry["name"])
        production = entry["key"]
        entry["production_key"] = production
        failures = []
        if production[:4] != gate:
            failures.append("gate")
        if survival[name] != survival[baseline]:
            failures.append("survival")
        if not failures and name != baseline:
            failures = _stability_failures(entry["stability_first"], reference["stability_first"])
        entry["guardrail_failures"] = failures
        entry["key"] = [*production[:5], float(not failures), *motion[name][1:]]
    return max(scored, key=lambda entry: entry["key"])


def _stability_rows(report: Mapping[str, Any], plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Take only the policy's evidence and verify every planned heading and reset once."""
    headings = report["headings"]
    if [cell["yaw_deg"] for cell in headings] != plan["heading_grid_deg"]:
        raise HandoffChoiceError("stability comparison requires the complete selection heading grid")
    rows = []
    for cell in headings:
        episodes = cell["episode_evidence"]
        if [row["seed"] for row in episodes] != plan["seeds"]:
            raise HandoffChoiceError("stability comparison requires every planned reset at each heading")
        for row in episodes:
            if row.get("yaw_deg") != cell["yaw_deg"]:
                raise HandoffChoiceError("stability comparison found an episode from another heading")
            rows.append({**(row.get("biped_hold") or {}), "reached_horizon": row["reached_horizon"]})
    return rows


def _require_complete_hold_pairs(model_dir: str | Path, candidates: Sequence[tuple[str, str, str]]) -> None:
    """Reject a half-saved handoff or an omitted final pair before any rollouts."""
    from ..run_layout import FINAL_PAIR_SUFFIX

    included = {name for name, _, _ in candidates}
    directory = Path(model_dir)
    for suffix in (".zip", "_vecnorm.pkl"):
        for path in directory.glob(f"*{suffix}"):
            name = path.name.removesuffix(suffix)
            if name not in included and (name in HANDOFF_CANDIDATE_NAMES or name.endswith(FINAL_PAIR_SUFFIX)):
                raise HandoffChoiceError(f"incomplete or omitted Hold candidate {name}")


def stance_certificate_episodes(curriculum: Mapping[str, Any]) -> int:
    """The six-heading certificate's seeds per heading: ``hold_report_episodes``, else ``min_eval_episodes``.

    The count ``stage_artifacts`` rolls the certificate with, so the
    selection grid ranks candidates on the panel size the gate certifies at.
    """
    from ..curriculum.stance_gate import DEFAULT_MIN_EVAL_EPISODES_STANCE

    declared = int(curriculum.get("min_eval_episodes", DEFAULT_MIN_EVAL_EPISODES_STANCE))
    report = curriculum.get("hold_report_episodes")
    return declared if report is None else int(report)


def stance_selection_plan(curriculum: Mapping[str, Any], *, seed_start: int = HANDOFF_SELECTION_SEED_START) -> dict:
    """The selection grid a ``hold_quality_heading/v1`` choice rolls: its seeds, size, headings and protocol."""
    from ..curriculum.stance_heading_gate import HEADING_GRID_DEG, HEADING_PROTOCOL

    episodes = stance_certificate_episodes(curriculum)
    return {
        "seeds": [int(seed_start) + index for index in range(episodes)],
        "episodes": episodes,
        "heading_grid_deg": list(HEADING_GRID_DEG),
        "protocol": HEADING_PROTOCOL,
    }


def choose_stance_heading_handoff(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
    final_stem: "str | Path | None" = None,
    seed_start: int = HANDOFF_SELECTION_SEED_START,
    stability_preview: bool = False,
) -> dict[str, Any] | None:
    """Choose a ``hold_quality_heading/v1`` stage's handoff by the certificate's statistic and record it.

    ``None`` when no candidate is complete.  Every distinct complete
    candidate is rolled on the six-heading selection grid from *seed_start*
    (``reporting.stance_report.roll_stance_heading_grid``: the certificate's
    headings, seeds per heading and statue references, the statue grid
    rolled once and shared), judged by the certificate's own gate and ranked
    by ``curriculum.stance_heading_gate.handoff_selection_key``. A positive
    ``hold_work_weight`` adds the selection panel's quietness tie-break
    unless the model opts out with ``HOLD_WORK_TIEBREAK = False``.
    For a work-priced anatomical biped, *stability_preview* shows how
    :func:`hold_stability_tiebreak` would rank the candidates. It requires
    matching task fingerprints, complete measurements on every candidate
    and a passing winner. This mode only returns a diagnostic. It never
    writes a choice or changes which policy the handoff loads. Raises
    :class:`HandoffChoiceError` (writing nothing) when the stage is not of
    the kind, its certificate rolls no episode, the selection seeds meet the
    certification panel's, or no candidate could be rolled.
    """
    from ..curriculum.stance_heading_gate import HANDOFF_SELECTION_RULE, handoff_selection_key
    from ..species_registry import env_class
    from .stance_report import roll_stance_heading_grid

    curriculum = stage_config["curriculum_kwargs"]
    if curriculum.get("gate_kind") != STANCE_HEADING_GATE_KIND:
        raise HandoffChoiceError(
            f"stage {stage} declares gate_kind {curriculum.get('gate_kind')!r}, not {STANCE_HEADING_GATE_KIND!r}"
        )
    candidates = handoff_candidates(model_dir, final_stem)
    if stability_preview:
        _require_complete_hold_pairs(model_dir, candidates)
    if not candidates:
        return None
    plan = stance_selection_plan(curriculum, seed_start=seed_start)
    episodes = int(plan["episodes"])
    if episodes < 1:
        raise HandoffChoiceError(
            f"stage {stage} rolls its certificate on {episodes} episodes (hold_report_episodes), so there is no "
            "grid to choose its handoff on"
        )
    certification = [PUBLICATION_SEED_START + index for index in range(episodes)]
    shared = shared_panel_seeds(plan["seeds"], certification)
    if shared:
        raise HandoffChoiceError(
            f"stage {stage}: the selection grid from seed {seed_start} shares {len(shared)} seed(s) with the "
            f"certification panel from seed {PUBLICATION_SEED_START} (first {shared[0]}); a handoff chosen on the "
            "certification draws would certify the best of several, so no handoff is chosen"
        )
    statue_cache: dict[Any, Any] = {}
    quiet_hold = stage_config["env_kwargs"].get("hold_work_weight", 0.0) > 0 and getattr(
        env_class(model_id), "HOLD_WORK_TIEBREAK", True
    )
    survival: dict[str, tuple[bool, ...]] = {}
    motion: dict[str, tuple[float, ...]] = {}
    rule = HANDOFF_SELECTION_RULE
    if stability_preview:
        if not quiet_hold or model_id.embodiment != "anatomical":
            raise HandoffChoiceError("stability_preview requires an anatomical biped Hold stage with work enabled")
        from ..task_fingerprint import (
            TaskFingerprintError,
            read_checkpoint_task_fingerprint,
            stage_task_fingerprint,
            validate_recorded_task,
        )

        # Check every archive before loading a policy or spending time on the grid.
        task = stage_task_fingerprint(model_id, stage, env_kwargs=stage_config["env_kwargs"])
        for name, stem, _ in candidates:
            try:
                validate_recorded_task(
                    read_checkpoint_task_fingerprint(f"{stem}.zip"), task, mode="resume_same_stage", artifact=name
                )
            except TaskFingerprintError as exc:
                raise HandoffChoiceError(str(exc)) from exc
        rule = (
            HANDOFF_SELECTION_RULE.partition(";")[0]
            + ", then more full-horizon episodes. Compare only identical survivors against the production choice. "
            + f"Require at least {_MIN_HOLD_REDUCTION:.0%} less p95 hold_loaded_slip_m, no higher p95 total_loaded_slip_m "
            + f"and at most {_MAX_MEAN_INCREASE:.0%} increases in mean "
            + ", ".join(_STABILITY_MEANS)
            + ". Rank eligible pairs by lower p95 Hold slide, full slide and Hold path, then lower median work "
            + "and command oscillation. Remaining ties keep the candidate order."
        )
    elif quiet_hold:
        rule = (
            HANDOFF_SELECTION_RULE.partition(";")[0]
            + ", then more full-horizon episodes, then lower post-settle medians on those episodes for "
            + ", ".join(_QUIET_HOLD_METRICS)
            + " in that order (unmeasured last). Remaining ties keep the candidate order."
        )

    def score(name: str, stem: str, vecnorm: str) -> tuple[dict[str, Any], tuple[float, ...]]:
        report, verdict = roll_stance_heading_grid(
            model_id,
            stage,
            stage_config=dict(stage_config),
            model_path=f"{stem}.zip",
            vecnorm_path=vecnorm,
            episodes=episodes,
            seed=seed_start,
            statue_cache=statue_cache,
            stability_first=stability_preview,
        )
        if report.get("seeds") != plan["seeds"]:  # the grid rolled is the plan recorded
            raise HandoffChoiceError(f"the selection grid of {name} rolled seeds other than the plan's")
        key = handoff_selection_key(verdict)
        extra = {}
        if stability_preview:
            rows = _stability_rows(report, plan)
            extra["stability_first"], motion[name] = hold_stability_tiebreak(rows)
            survival[name] = tuple(row["reached_horizon"] for row in rows)
        if quiet_hold:
            extra["quiet_hold"], tiebreak = _quiet_hold_tiebreak(report)
            key += tiebreak
        return {
            "passed": verdict.passed,
            "key": list(key),
            "n_seeds": verdict.n_seeds,
            "n_clean_seeds": verdict.n_clean_seeds,
            "clean_seed_lcb": verdict.clean_seed_lcb,
            "headings_passed": [float(yaw) for yaw, heading in verdict.per_heading if heading.passed],
            "failures": list(verdict.failures),
            **extra,
        }, key

    scored, winner, best_key = _rank(candidates, score, stage=stage, deduplicate=True, require_scores=stability_preview)
    preview_info = None
    if stability_preview:
        if not winner["passed"] or not any(survival[winner["name"]]):
            raise HandoffChoiceError(f"stage {stage}: no candidate passed the Hold selection gate")
        preview_info = {
            "production_selected": winner["name"],
            "min_hold_reduction": _MIN_HOLD_REDUCTION,
            "max_mean_increase": _MAX_MEAN_INCREASE,
        }
        winner = _guarded_preview(scored, winner, survival, motion)
        best_key = tuple(winner["key"])
    return _record_choice(
        model_dir,
        model_id=model_id,
        stage=stage,
        stage_config=stage_config,
        kind=STANCE_HEADING_GATE_KIND,
        rule=rule,
        seed_start=seed_start,
        plan=plan,
        scored=scored,
        winner=winner,
        best_key=best_key,
        extra=preview_info,
        preview=stability_preview,
    )


# ── the recover gate ─────────────────────────────────────────────────────────

#: The rule a ``recover_quality/v1`` stage's handoff is chosen by (decision D-D80), as the choice record states it:
#: the gate's own verdict and bounds on a selection panel of each candidate, paired against the required nulls
#: rolled on the same seeds, never its reward (:func:`recovery_selection_key`).  Kept here rather than beside the gate
#: in ``curriculum.recovery_gate``, whose source the recovery calibration's measurement records.
RECOVERY_SELECTION_RULE = (
    "passed, then the episode success LCB95, then the smallest paired policy-minus-null success LCB95 "
    "(larger first); ties keep the candidate order"
)


def recovery_selection_key(result: Any) -> tuple[float, ...]:
    """How a candidate checkpoint's recover selection panel ranks for the handoff: by the gated statistic, larger first.

    ``(passed, success_lcb, paired_delta_lcb)`` of a
    ``curriculum.recovery_gate.RecoveryGateResult``: a panel the gate would
    pass before one it would fail, then the certifying success bound, then
    the weakest paired bound against the required nulls (the combined result
    reports the minimum).  A value the panel did not measure (NaN, or no
    paired criterion) ranks below every measured one.  The order is
    :data:`RECOVERY_SELECTION_RULE`.
    """

    def measured(value: float | None) -> float:
        return float(value) if value is not None and math.isfinite(value) else -math.inf

    return (
        1.0 if result.passed else 0.0,
        measured(result.success_lcb),
        measured(result.paired_delta_lcb),
    )


def choose_recovery_handoff(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
    final_stem: "str | Path | None" = None,
    seed_start: int = HANDOFF_SELECTION_SEED_START,
    algorithm: str = "ppo",
) -> dict[str, Any] | None:
    """Choose a ``recover_quality/v1`` stage's handoff by the frozen gate's statistic and record it.

    ``None`` when no candidate is complete.  The stage directory is
    *model_dir*'s parent, whose ``gate_resolution.json`` holds the frozen
    gate.  Every distinct complete candidate, and the comparison family's
    nulls, are rolled on the selection panel from *seed_start*
    (``harnesses.freeze_recovery_gate.roll_recovery_selection``: the frozen
    judge, the frozen panel's size), judged by
    ``curriculum.gate_resolver.evaluate_recovery_selection`` and ranked by
    :func:`recovery_selection_key`.  *algorithm* is the
    stage's (``"ppo"`` or ``"sac"``): the candidates are loaded as it, as the
    certification panel loads the handoff.  The record also binds the frozen
    ``resolution_sha256`` and records the algorithm.  Raises (writing nothing) when
    the stage is not of the kind, its resolution is missing, stale or
    invalid, the selection seeds meet the certification panel's, or no
    candidate could be rolled.
    """
    from ..curriculum.gate_resolver import evaluate_recovery_selection
    from ..harnesses.freeze_recovery_gate import roll_recovery_selection

    curriculum = stage_config["curriculum_kwargs"]
    if curriculum.get("gate_kind") != RECOVERY_GATE_KIND:
        raise HandoffChoiceError(
            f"stage {stage} declares gate_kind {curriculum.get('gate_kind')!r}, not {RECOVERY_GATE_KIND!r}"
        )
    candidates = handoff_candidates(model_dir, final_stem)
    if not candidates:
        return None
    distinct: dict[str, tuple[str, str, str]] = {}
    for name, stem, vecnorm in candidates:
        distinct.setdefault(_pair_content(f"{stem}.zip", vecnorm), (name, f"{stem}.zip", vecnorm))
    # One distinct pair is the choice whatever it scores (_rank): the resolution is still validated and the
    # selection seeds checked, but nothing is rolled.
    selection = roll_recovery_selection(
        Path(model_dir).parent,
        list(distinct.values()) if len(distinct) > 1 else [],
        model_id=model_id,
        stage=stage,
        seed_start=seed_start,
        algorithm=algorithm,
    )

    def score(name: str, stem: str, vecnorm: str) -> tuple[dict[str, Any], tuple[float, ...]]:
        rolled = selection.policies[name]
        if isinstance(rolled, Exception):
            raise rolled
        result = evaluate_recovery_selection(selection.resolution, rolled, selection.nulls)
        key = recovery_selection_key(result)
        return {
            "passed": result.passed,
            "key": list(key),
            "n_episodes": len(rolled),
            "n_successes": sum(1 for outcome in rolled.values() if outcome),
            "success_lcb": result.success_lcb,
            "paired_delta_lcb": result.paired_delta_lcb,
            "failures": list(result.failures),
        }, key

    scored, winner, best_key = _rank(candidates, score, stage=stage, deduplicate=True)
    return _record_choice(
        model_dir,
        model_id=model_id,
        stage=stage,
        stage_config=stage_config,
        kind=RECOVERY_GATE_KIND,
        rule=RECOVERY_SELECTION_RULE,
        seed_start=seed_start,
        plan={
            "seeds": list(selection.seeds),
            "episodes": len(selection.seeds),
            "required_nulls": list(selection.required_nulls),
            "null_successes": {
                controller: sum(1 for outcome in outcomes.values() if outcome)
                for controller, outcomes in selection.nulls.items()
            },
        },
        scored=scored,
        winner=winner,
        best_key=best_key,
        extra={"resolution_sha256": selection.resolution_sha256, "algorithm": algorithm.lower()},
    )


# ── whether a recorded choice still stands ───────────────────────────────────


def recorded_choice_problem(
    *,
    model_id: ModelId,
    stage: "int | str",
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
) -> str | None:
    """Why the stage's recorded choice must be made again (``None``: it stands), for the kinds of D-D80.

    It stands when ``handoff_choice.json`` alongside the checkpoints is valid
    (``checkpoints.recorded_handoff_choice``), was made under the gate kind,
    gate and task the stage declares now, still ranks exactly the stage's
    pairs (``checkpoints.handoff_choice_candidates_problem``), scored every
    one of them (none recorded with an ``error``), and was made on the
    selection plan the stage would make now (the hold grid's seeds; the
    recover stage's frozen ``resolution_sha256``).
    """
    from ..curriculum.checkpoints import handoff_choice_candidates_problem, recorded_handoff_choice
    from ..curriculum.gate_resolver import require_gate_resolution
    from ..curriculum.gate_schema import gate_config_sha256, gate_config_view
    from ..task_fingerprint import stage_task_fingerprint

    curriculum = stage_config["curriculum_kwargs"]
    kind = curriculum.get("gate_kind")
    choice, problem = recorded_handoff_choice(model_dir)
    if choice is None:
        return problem or "handoff_choice.json is absent"
    if choice.get("gate_kind") != kind or choice.get("gate_sha256") != gate_config_sha256(gate_config_view(curriculum)):
        return "it was made under another gate"
    task = stage_task_fingerprint(model_id, stage, env_kwargs=dict(stage_config["env_kwargs"]))["task_sha256"]
    if choice.get("task_sha256") != task:
        return "it was made on another task"
    stale = handoff_choice_candidates_problem(choice, model_dir)
    if stale is not None:
        return stale
    unscored = [
        entry.get("name") for entry in choice.get("candidates", ()) if isinstance(entry, Mapping) and entry.get("error")
    ]
    if unscored:
        # A candidate whose panel raised (a transient I/O or memory fault) ranked last; roll the choice again rather
        # than keep a ranking that never measured it.
        return f"its selection panel of {', '.join(map(str, unscored))} could not be rolled"
    plan = choice.get("plan")
    seeds = plan.get("seeds") if isinstance(plan, Mapping) else None
    if kind == STANCE_HEADING_GATE_KIND:
        start = choice.get("selection_seed_start")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or seeds != stance_selection_plan(curriculum, seed_start=start)["seeds"]
        ):
            return "its selection grid is not the one the stage's certificate size plans now"
    elif kind == RECOVERY_GATE_KIND:
        stage_dir = Path(model_dir).parent
        resolution = require_gate_resolution(stage_dir, current_task_sha256=task)
        if choice.get("resolution_sha256") != resolution.get("resolution_sha256"):
            return "it was made under another frozen gate resolution"
    return None


def choose_handoff(
    model_id: ModelId,
    stage: "int | str",
    *,
    stage_config: Mapping[str, Any],
    model_dir: "str | Path",
    final_stem: "str | Path | None" = None,
    algorithm: str = "ppo",
) -> dict[str, Any] | None:
    """Choose the handoff of a ``hold_quality_heading/v1`` or ``recover_quality/v1`` stage (D-D80).

    *algorithm* is the stage's; the recover stage loads its candidates as it (the
    hold's loader reads it from each archive).
    """
    kind = stage_config["curriculum_kwargs"].get("gate_kind")
    if kind == STANCE_HEADING_GATE_KIND:
        return choose_stance_heading_handoff(
            model_id, stage, stage_config=stage_config, model_dir=model_dir, final_stem=final_stem
        )
    if kind == RECOVERY_GATE_KIND:
        return choose_recovery_handoff(
            model_id, stage, stage_config=stage_config, model_dir=model_dir, final_stem=final_stem, algorithm=algorithm
        )
    raise HandoffChoiceError(f"stage {stage}'s gate kind {kind!r} does not choose its handoff here")
