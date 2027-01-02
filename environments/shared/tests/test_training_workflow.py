"""Keep the manual Actions form aligned with the models available to the managed CLI."""

import re

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.species_names import model_ids, species_ids

WORKFLOW = (REPOSITORY_ROOT / ".github/workflows/train.yml").read_text(encoding="utf-8")


def _choices(name: str) -> list[str]:
    # Like test_ci_tool_pins, avoid adding a YAML dependency to the test extra.
    field = re.split(r"^      \w+:", WORKFLOW.split(f"\n      {name}:\n", 1)[1], maxsplit=1, flags=re.MULTILINE)[0]
    assert "type: choice" in field
    return re.findall(r"^          - (\w+)$", field, re.MULTILINE)


def test_all_models_can_be_selected_for_training():
    assert _choices("species") == list(species_ids())
    assert set(_choices("embodiment")) == {m.embodiment for m in model_ids()}
    assert _choices("mode") == ["preflight", "train"]
    # The form has independent dropdowns. Reject invalid pairs before the expensive setup.
    assert WORKFLOW.index('require_model_id(os.environ["SPECIES"], os.environ["EMBODIMENT"])') < WORKFLOW.index(
        "download.pytorch.org"
    )


def test_dispatch_uses_the_managed_cli_and_preserves_failed_run_output():
    assert "\n  workflow_dispatch:\n" in WORKFLOW
    assert "\npermissions:\n  contents: read\n\n" in WORKFLOW
    assert "persist-credentials: false" in WORKFLOW
    run, upload = WORKFLOW.split("      - name: Save console output", 1)
    assert "python -m environments.shared.train" in run
    for key in ("species", "embodiment", "mode", "behavior", "seed", "total_timesteps"):
        flag = key.replace("_", "-")
        assert f'--{flag} "${key.upper()}"' in run
    assert "set -euo pipefail" in run and 'tee "$MESOZOIC_LOGS_ROOT/console.log"' in run
    assert "if: always()" in upload and "actions/upload-artifact@" in upload
    root = "${{ runner.temp }}/mesozoic-logs"
    assert f"MESOZOIC_LOGS_ROOT: {root}" in run and f"path: {root}/" in upload
    assert "include-hidden-files: true" in upload


def test_screen_tasks_are_routed_through_the_notebook(tmp_path):
    """Exercise the real notebook cells through preflight without SB3 or a cloud runtime."""
    from .test_marine_notebook import OPEN, _run, _select

    for species, behavior, rollout in (
        ("stegosaurus_stenops", "locomote", 168),
        ("quetzalcoatlus_northropi", "glide", 800),
    ):
        ns = dict(repo_root=tmp_path, IN_COLAB=False)
        session = _select(ns, SPECIES=species, BEHAVIOR=behavior, MODE="preflight", USE_GOOGLE_DRIVE=False)
        _run(ns, OPEN)
        assert ns["RECIPES"][behavior]["rollout_steps"] == rollout
        assert session.run_dir is None and session.config.run_kind == "screen"
        assert ns["BASELINE"]["steps"] == 1
