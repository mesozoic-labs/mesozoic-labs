"""A three-stage advancing ladder for the curriculum-mechanics tests.

The land curriculum mixes numbered stages with Recover and Follow Direction,
whose gates are judged separately. The tests that pin how the command-line curriculum
walks a ladder (reuse of every ancestor but the target, ``--retrain-from``
covering a node and its descendants, a handoff two nodes deep, the manager
advanced once per numbered node) keep Recover as an off-chain sibling of
Locomote and replace Follow Direction in a copy of the configs with
an advancing node, ``behavior``, legacy number 3 (the only id that
number may carry, ``stage_manifest.LEGACY_STAGE_IDS``), warm-started from
the locomote stage, labelled :data:`LADDER_LEAF_LABEL` and configured by a copy of
the model's ``locomote.toml``.  It is a stand-in for a third advancing
stage, not the removed hunt: no hunt reward, label or gate is restored.

In the copy the locomote stage and the appended node are command-free advancing nodes
(``stage_toml_helpers.command_free_walk``): the committed locomote stage runs a live
command and is judged after its stage on its ``command_tracking/v1`` panel
(decision D-D62), and a node warm-started from a live locomote stage may not ramp its
cruise in, while the mechanics these tests pin need an in-training advancing
gate on every node of the ladder.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from environments.shared.tests.stage_toml_helpers import command_free_walk

#: The recipe label of the appended node (``hunt`` is retired, decision D-D59).
LADDER_LEAF_LABEL = "sprint"
#: The appended node's id and legacy number.
LADDER_LEAF_ID = "behavior"
LADDER_LEAF_NUMBER = 3

_LEAF_ENTRY = (
    "\n"
    f'id = "{LADDER_LEAF_ID}"\n'
    f'config = "{LADDER_LEAF_ID}.toml"\n'
    f"legacy_number = {LADDER_LEAF_NUMBER}\n"
    'warm_start_from = "locomote"\n'
    f'recipe = "{LADDER_LEAF_LABEL}"\n'
    "deliverable = true\n"
)


def install_three_stage_ladder(configs_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy the committed ``configs/`` to *configs_root*, substitute the third advancing node for follow_direction,
    and point both readers of the configs root (the stage manifest and the stage config loader) at the copy.

    Returns *configs_root*.  Every model gets the node, so a test may use any of them.
    """
    from environments.shared import config as config_module
    from environments.shared import stage_manifest as stage_manifest_module

    source = stage_manifest_module._CONFIGS_DIR
    shutil.copytree(source, configs_root, dirs_exist_ok=True)
    for manifest in sorted(configs_root.glob("*/*/stages.toml")):
        model_dir = manifest.parent
        walk = command_free_walk((model_dir / "locomote.toml").read_text())
        (model_dir / "locomote.toml").write_text(walk)
        (model_dir / f"{LADDER_LEAF_ID}.toml").write_text(walk)
        # Exercise the explicit graph override instead of editing the shared template.
        header = f'schema = "{stage_manifest_module.STAGE_MANIFEST_SCHEMA_V2}"\n'
        hold, recover, locomote, follow = (
            f'\nid = "{entry.id}"\nconfig = "{entry.config_file}"\nrecipe = "{entry.recipe}"\ndeliverable = true\n'
            + (f"legacy_number = {entry.legacy_number}\n" if entry.legacy_number else "")
            + (f'warm_start_from = "{entry.warm_start_from}"\n' if entry.warm_start_from else "")
            for entry in stage_manifest_module.load_stage_manifest_file(manifest).stages
        )
        locomote = locomote.replace('warm_start_from = "recover"', 'warm_start_from = "hold"')
        ladder = (header, hold, locomote, _LEAF_ENTRY, recover)
        manifest.write_text("[[stages]]".join(ladder), encoding="utf-8")
    monkeypatch.setattr(stage_manifest_module, "_CONFIGS_DIR", configs_root)
    monkeypatch.setattr(config_module, "_CONFIGS_DIR", configs_root)
    return configs_root
