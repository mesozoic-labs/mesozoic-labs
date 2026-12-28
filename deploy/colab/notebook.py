"""Build one Colab kernel request from the code cells of a pinned SB3 notebook."""

import ast
import hashlib
import inspect
import json
import re

# The CLI owns the checkout, output identity, persistence and disconnect controls.
_FORM = {
    "SPECIES",
    "EMBODIMENT",
    "BEHAVIOR",
    "ALGORITHM",
    "SEED",
    "MODE",
    "RUN_KIND",
    "RUN_LABEL",
    "TRUNK_FROM",
    "RETRAIN_FROM",
    "STAGE_OVERRIDE",
    "CHECKPOINT_PATH",
    "TOTAL_TIMESTEPS",
    "CHECKPOINT_EVERY",
    "EVAL_FREQ",
    "N_ENVS",
    "CRITIC_PHASE",
    "EVAL_WORKERS",
    "EVAL_SEEDS",
    "RECORD_FORCES",
    "VERBOSE",
}


def build_script(notebook: str, revision: str, settings: dict, run_id: str, attempt: int) -> str:
    """Parameterize literal form assignments only. Do not reconstruct the notebook's training loop."""
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch("[A-Za-z0-9_-]{1,255}", run_id):
        raise ValueError("Expected a full commit SHA and a plain run ID")
    if not {"SPECIES", "SEED"} <= settings.keys() <= _FORM:
        raise ValueError("Provide SPECIES, SEED and supported SB3 form fields only")
    if (
        type(attempt) is not int
        or attempt < 1
        or settings.get("MODE", "train") != ("train" if attempt == 1 else "resume")
    ):
        raise ValueError("Use train for the first attempt and explicit resume thereafter")
    if attempt == 1 and (settings.get("CHECKPOINT_PATH") or settings.get("STAGE_OVERRIDE")):
        raise ValueError("Only an explicit resume can specify a checkpoint or stage")

    overrides = dict(settings, REPO_REF=revision, USE_GOOGLE_DRIVE=True, AUTO_DISCONNECT=True)
    cells = []
    for cell in json.loads(notebook)["cells"]:
        if cell["cell_type"] != "code":
            continue
        tag = cell["metadata"]["id"]
        lines = "".join(cell["source"]).splitlines(keepends=True)
        if tag in ("setup", "settings", "identity", "training-options"):
            for i, line in enumerate(lines):
                name, _, literal = line.partition(" = ")
                value, form, _ = literal.partition("# @param")
                if name in overrides and form:
                    chosen = overrides.pop(name)
                    if type(chosen) is not type(ast.literal_eval(value.strip())):
                        raise ValueError(f"Wrong type for {name}")
                    lines[i] = f"{name} = {chosen!r}\n"
        source = "".join(lines)
        compile(source, f"sb3_training.ipynb#{tag}", "exec")
        cells.append((tag, source))
    tags = [tag for tag, _ in cells]
    required = [
        "setup",
        "settings",
        "identity",
        "training-options",
        "confirm",
        "storage",
        "plan",
        "preflight",
        "baseline",
        "progress",
        "helpers",
        "resume",
        "train",
        "evaluate",
        "plots",
        "replays",
        "verify",
        "finish",
    ]
    if (
        overrides
        or len(set(tags)) != len(tags)
        or tags[-1:] != ["finish"]
        or [tag for tag in tags if tag in required] != required
    ):
        raise ValueError("Incompatible SB3 notebook cells or form controls")

    stable = {k: v for k, v in settings.items() if k not in ("MODE", "STAGE_OVERRIDE", "CHECKPOINT_PATH")}
    identity = dict(
        run_id=run_id,
        revision=revision,
        species=settings["SPECIES"],
        seed=settings["SEED"],
        behavior=settings.get("BEHAVIOR", "hold"),
        settings_hash=hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest(),
    )
    # The setup cell installs the checkout, so the runner must be self-contained until then.
    return f"{inspect.getsource(_execute)}\n_execute({cells!r}, {identity!r}, {attempt})\n"


def _execute(cells, identity, attempt):
    """Runs on the new Colab VM only. One namespace preserves Run all semantics."""
    import json
    import os
    import re
    import time
    import zipfile
    from contextlib import suppress
    from dataclasses import replace
    from datetime import datetime, timezone
    from functools import partial
    from pathlib import Path
    from unittest.mock import patch

    from google.colab import drive

    run_id = identity["run_id"]
    mount = Path("/content/drive")
    root = mount / "MyDrive" / "mesozoic-labs"
    receipt = root / "colab-runs" / run_id / f"{attempt}.json"
    local = Path("/content/mesozoic-status.json")
    scope = {"__name__": "__main__"}
    progress = {}
    next_update = 0
    claimed = False

    def mounted(mountpoint):
        if Path(mountpoint) != mount or not os.path.ismount(mount) or not (mount / "MyDrive").is_dir():
            raise RuntimeError("The CLI must mount Drive before submission")

    def status(event, **details):
        directory = scope.get("RUN_DIR")
        row = dict(
            identity,
            attempt=attempt,
            utc=datetime.now(timezone.utc).isoformat(),
            path=str(directory) if directory else None,
            event=event,
            **progress,
            **details,
        )
        data = json.dumps(row)
        print("MESOZOIC_STATUS", data, flush=True)
        for target in [local, receipt] if claimed and os.path.ismount(mount) else [local]:
            tmp = target.with_suffix(".tmp")
            tmp.write_text(data)
            tmp.replace(target)

    def observe(stage, snapshot):
        nonlocal next_update
        display_progress(stage, snapshot)
        if time.monotonic() < next_update and snapshot["state"] == "training" and stage == progress.get("stage"):
            return
        progress.update(stage=stage)
        for field in ("state", "unit", "steps", "target", "steps_per_second", "latest_checkpoint"):
            progress[field] = snapshot.get(field)
        next_update = time.monotonic() + 60
        status("training")

    def halt(*args, **kwargs):
        # A failed gate can release the VM before the trainer raises. Record
        # the stop first without interfering with the notebook's own cleanup.
        with suppress(OSError):
            status("failed", error="CurriculumHalt")
        original_halt(*args, **kwargs)

    def check_run():
        from environments.shared.result_bundle import read_bundle_status, read_trunk_record
        from environments.shared.run_layout import StageLayout
        from environments.shared.run_tree import run_tree_name
        from environments.shared.stage_manifest import find_stage_dir

        config = scope["CONFIG"]
        tree_name = run_tree_name(config.algorithm, run_kind=config.run_kind)
        directory = scope["MODEL_ID"].path(root / "logs") / tree_name / run_id
        if attempt == 1:
            if directory.exists():
                raise FileExistsError("Refusing to train over an existing run")
            return
        if previous["path"] != str(directory) or read_bundle_status(directory) in ("complete", "failed"):
            raise ValueError("Expected the original unfinished run")
        original = json.loads((directory / "provenance.json").read_text())
        expected = dict(
            run_id=run_id,
            training_seed=config.seed,
            species=config.species,
            embodiment=config.embodiment,
            algorithm=config.algorithm.upper(),
            run_kind=config.run_kind,
            repository_commit=identity["revision"],
        )
        if any(original.get(k) != v for k, v in expected.items()):
            raise ValueError("Run provenance changed")
        # Do not select a different certified parent if a new candidate
        # appeared while this child was interrupted.
        parent = read_trunk_record(directory)
        if parent is None or config.trunk_from not in ("auto", parent) or not re.fullmatch("[A-Za-z0-9_-]*", parent):
            raise ValueError("Missing or changed parent run")
        scope["TRUNK_FROM"] = parent
        scope["CONFIG"] = scope["session"].config = replace(config, trunk_from=parent)
        stage = config.stage_override or config.behavior
        layout = StageLayout(find_stage_dir(directory, stage))
        if (
            stage != previous["stage"]
            or layout.file("gate_verdict.json").exists()
            or any(layout.checkpoints.glob("*_final*"))
        ):
            raise ValueError("Expected the interrupted stage without final outputs")
        # The pinned resume cell checks stage membership, budget and the newest
        # intact checkpoint/VecNormalize pair together before continuing PPO.

    def continue_swimmer(tree):
        # The notebook's swimmer budget is ADDITIONAL steps. Bind it to the saved
        # policy counter, which can lag the last observed rollout.
        from environments.shared.swimmer_config import timestep_budget

        source = Path(previous["path"])
        relative = scope["CHECKPOINT_PATH"]
        match = re.fullmatch(rf"checkpoints/{re.escape(identity['behavior'])}-([1-9][0-9]*)\.zip", relative)
        if not match or source.resolve().parent != tree.resolve():
            raise ValueError("Expected a periodic checkpoint from this swimmer's previous attempt")
        policy = source / relative
        saved = json.loads((source / "settings.json").read_text())
        latest = json.loads((source / "progress.json").read_text())
        if (
            any(saved[key] != identity[key] for key in ("species", "behavior", "seed"))
            or latest.get("latest_checkpoint") != relative
            or previous["stage"] != identity["behavior"]
            or latest["state"] not in ("training", "checkpoint")
            or any((source / file).exists() for file in ("training.json", "screen.json", f"{identity['behavior']}.zip"))
        ):
            raise ValueError("Swimmer identity, status or latest checkpoint changed")
        with zipfile.ZipFile(policy) as archive:
            steps = json.loads(archive.read("data"))["num_timesteps"]
        budget = int(scope["TOTAL_TIMESTEPS"]) if scope["TOTAL_TIMESTEPS"] else None
        total = timestep_budget(identity["species"], identity["behavior"], budget)
        if (
            steps != int(match[1])
            or not saved["initial_decisions"] < steps < total
            or total != latest["target_decisions"]
            or total != saved["initial_decisions"] + saved["requested_decisions"]
        ):
            raise ValueError("Inconsistent swimmer checkpoint or no remaining budget")
        scope.update(CHECKPOINT_PATH=str(policy), TOTAL_TIMESTEPS=str(total - steps))

    try:
        mounted(mount)
        receipt.parent.mkdir(parents=True, exist_ok=attempt > 1)
        if attempt > 1:
            previous = json.loads(receipt.with_name(f"{attempt - 1}.json").read_text())
            if (
                any(previous.get(k) != v for k, v in identity.items())
                or previous.get("attempt") != attempt - 1
                or previous.get("event") != "training"
                or previous.get("state") not in ("training", "checkpoint")
                or not previous.get("path")
                or not previous.get("stage")
            ):
                raise ValueError("Resume requires a matching unfinished run")
        # Keep a receipt for every attempt, including interrupted swimmer segments.
        receipt.touch(exist_ok=False)
        claimed = True
        for tag, code in cells:
            if tag != "finish":  # Leave 'verified' visible during Drive flush and disconnect.
                status("training" if tag == "train" or (tag == "resume" and attempt > 1) else tag)
            if tag == "confirm":
                from notebook_support.sb3 import marine_training

                marine = identity["species"] in marine_training.SPECIES
                if marine:
                    tree = root / "logs" / marine_training.run_tree(identity["species"], identity["behavior"])
                    if attempt > 1:
                        continue_swimmer(tree)
                else:
                    scope["RUN_ID"] = run_id
            cell = compile(code, f"sb3_training.ipynb#{tag}", "exec")
            if tag == "storage":
                mounted(mount)
                if marine:
                    scope["session"].swimmer_output = tree / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                else:
                    check_run()
                # The CLI already completed consent. Preserve the notebook's own
                # storage decisions and fail closed if the mount disappeared.
                with patch.object(drive, "mount", mounted):
                    exec(cell, scope)
            elif tag in ("plots", "replays"):
                # Show the saved paths in the terminal. Media generation and
                # verification still run, without streaming MP4s over Jupyter.
                items = getattr(scope["session"], tag)()
                paths = tuple(replace(item, show=partial(print, item.path)) for item in items)
                with patch.object(scope["session"], tag, return_value=paths):
                    exec(cell, scope)
            elif tag == "train" and not marine:
                from notebook_support.sb3 import curriculum

                original_halt = curriculum.halt
                with patch.object(curriculum, "halt", halt):
                    exec(cell, scope)
            else:
                exec(cell, scope)
            if tag == "setup" and (not scope["IN_COLAB"] or scope["requested_commit"] != identity["revision"]):
                raise RuntimeError("Wrong runtime or repository revision")
            if tag == "confirm":
                scope["session"].display_inline = False
            if tag == "progress":
                display_progress = scope["on_progress"]
                scope["on_progress"] = observe
            if tag == "verify":
                status("verified")
    except BaseException as exc:  # noqa: BLE001 - sanitize every failure crossing the CLI boundary.
        with suppress(OSError):
            status("failed", error=type(exc).__name__)
        raise RuntimeError(f"SB3 notebook failed ({type(exc).__name__})") from None
