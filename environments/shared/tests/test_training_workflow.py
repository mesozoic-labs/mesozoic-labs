"""Keep the manual Actions form aligned with the models available to the managed CLI."""

import json
import os
import re
import runpy
import subprocess
import textwrap

import pytest

from environments.shared.motion import aerial_config
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.species_names import model_ids, species_ids
from environments.shared.swimmer_config import SPECIES as SWIMMERS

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
    assert _choices("run_kind") == ["certify", "screen"]
    # The form has independent dropdowns. Reject invalid pairs before the expensive setup.
    assert WORKFLOW.index('require_model_id(os.environ["SPECIES"], os.environ["EMBODIMENT"])') < WORKFLOW.index(
        "download.pytorch.org"
    )


def test_dispatch_uses_the_managed_cli_and_preserves_failed_run_output():
    assert "\n  workflow_dispatch:\n" in WORKFLOW
    assert "\npermissions:\n  contents: read\n  actions: read\n\n" in WORKFLOW
    assert "persist-credentials: false" in WORKFLOW
    run, upload = WORKFLOW.split("      - name: Save console output", 1)
    assert "python -m environments.shared.train" in run
    for key in ("species", "embodiment", "mode", "behavior", "seed", "total_timesteps", "run_kind", "trunk_from"):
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
        *(("quetzalcoatlus_northropi", name, 800) for name in aerial_config.BEHAVIORS),
    ):
        ns = dict(repo_root=tmp_path, IN_COLAB=False)
        session = _select(ns, SPECIES=species, BEHAVIOR=behavior, MODE="preflight", USE_GOOGLE_DRIVE=False)
        _run(ns, OPEN)
        assert ns["RECIPES"][behavior]["rollout_steps"] == rollout
        assert session.run_dir is None and session.config.run_kind == "screen"
        assert ns["BASELINE"]["steps"] == 1
        if species in aerial_config.SPECIES:
            assert ns["RECIPES"][behavior]["budget"] == (32_000 if behavior == "glide" else 800)
            with session.make_env() as env:
                assert env.observation_space.shape == ((18,) if behavior == "glide" else (21,))


def _dispatch(monkeypatch, **overrides):
    source = textwrap.dedent(WORKFLOW.split("python - <<'PY'\n", 1)[1].split("\n          PY", 1)[0])
    defaults = dict(
        SPECIES="quetzalcoatlus_northropi",
        EMBODIMENT="anatomical",
        MODE="train",
        SEED="0",
        TOTAL_TIMESTEPS="800",
        BEHAVIOR="",
        RUN_KIND="certify",
        TRUNK_FROM="auto",
        PARENT_RUN="",
    )
    for name, value in (defaults | overrides).items():
        monkeypatch.setenv(name, value)
    exec(source, {})


def test_flight_actions_validate_inputs_before_training(monkeypatch):
    for behavior in ("", "glide", *aerial_config.BEHAVIORS):
        _dispatch(monkeypatch, BEHAVIOR=behavior)
    for name, value in (("BEHAVIOR", "walk"), ("TOTAL_TIMESTEPS", "801"), ("SEED", str(2**32))):
        with pytest.raises(SystemExit):
            _dispatch(monkeypatch, **{name: value})


@pytest.mark.parametrize("species", SWIMMERS)
def test_swimming_actions_require_artifacts_only_for_certifying_a_child(monkeypatch, species):
    for behavior in ("", "hold", "recover", "locomote", "follow_direction"):
        settings = {"SPECIES": species, "BEHAVIOR": behavior}
        _dispatch(monkeypatch, **settings, RUN_KIND="screen")
        if behavior in ("", "hold"):
            _dispatch(monkeypatch, **settings)
            _dispatch(monkeypatch, **settings, PARENT_RUN="123")
        else:
            with pytest.raises(SystemExit, match="PARENT_RUN"):
                _dispatch(monkeypatch, **settings)
            _dispatch(monkeypatch, **settings, PARENT_RUN="123")
            _dispatch(monkeypatch, **settings, PARENT_RUN="123", TRUNK_FROM="trusted-s42")


@pytest.mark.parametrize(
    "overrides",
    [
        {"SPECIES": "velociraptor_mongoliensis"},
        {"BEHAVIOR": "hold", "TRUNK_FROM": "prior"},
        {"BEHAVIOR": "glide"},
        {"RUN_KIND": "screen"},
        {"RUN_KIND": "quick_test"},
        {"TRUNK_FROM": "../unsafe"},
        {"TRUNK_FROM": ""},
        {"PARENT_RUN": "-1"},
        {"PARENT_RUN": "12\n3"},
        {"PARENT_RUN": "main"},
        {"TOTAL_TIMESTEPS": "0"},
    ],
)
def test_invalid_dispatch_never_downloads_a_policy(monkeypatch, overrides):
    settings = {"SPECIES": SWIMMERS[0], "BEHAVIOR": "recover", "PARENT_RUN": "123"} | overrides
    with pytest.raises(SystemExit):
        _dispatch(monkeypatch, **settings)


def test_only_successful_main_dispatch_artifacts_are_eligible(monkeypatch, tmp_path):
    previous = REPOSITORY_ROOT / ".github/scripts/training_parent.py"
    assert WORKFLOW.index("python .github/scripts/training_parent.py") < WORKFLOW.index("actions/download-artifact@")
    assert "name: ${{ steps.parent.outputs.artifact }}" in WORKFLOW and "run-id: ${{ inputs.parent_run }}" in WORKFLOW
    repository = "owner/labs"
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_REPOSITORY", repository)
    monkeypatch.setenv("PARENT_RUN", "123")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    sha, main = "a" * 40, "b" * 40
    record = dict(
        id=123,
        repository={"full_name": repository},
        head_repository={"full_name": repository},
        event="workflow_dispatch",
        path=".github/workflows/train.yml",
        head_branch="main",
        head_sha=sha,
        status="completed",
        conclusion="success",
        run_attempt=2,
    )
    responses = {
        "actions/runs/123": record,
        "git/ref/heads/main": {"object": {"sha": main}},
        f"compare/{sha}...{main}": {"status": "ahead"},
    }

    def api(command):
        assert command[:2] == ["gh", "api"] and command[2].startswith(f"repos/{repository}/")
        return json.dumps(responses[command[2].removeprefix(f"repos/{repository}/")])

    monkeypatch.setattr(subprocess, "check_output", api)
    for change in (
        {"id": 42},
        {"repository": {"full_name": "fork/labs"}},
        {"head_repository": {"full_name": "fork/labs"}},
        {"path": ".github/workflows/other.yml"},
        {"head_branch": "feature"},
        {"status": "in_progress"},
        {"conclusion": "failure"},
        {"event": "pull_request"},
        {"run_attempt": "2\nother=3"},
    ):
        responses["actions/runs/123"] = record | change
        with pytest.raises(ValueError, match="successful"):
            runpy.run_path(str(previous), run_name="__main__")
    responses["actions/runs/123"] = record
    responses[f"compare/{sha}...{main}"] = {"status": "diverged"}
    with pytest.raises(ValueError, match="history"):
        runpy.run_path(str(previous), run_name="__main__")
    assert not output.exists()
    responses[f"compare/{sha}...{main}"] = {"status": "ahead"}
    runpy.run_path(str(previous), run_name="__main__")
    assert output.read_text() == "artifact=training-123-2\n"


@pytest.mark.skipif(os.name != "posix", reason="The manual workflow uses Bash on the Ubuntu runner.")
def test_restore_preserves_all_ancestors_and_seed_history_but_no_other_tree(tmp_path):
    code = (
        WORKFLOW.split("      - name: Restore only", 1)[1]
        .split("        run: |\n", 1)[1]
        .split("\n      - name:", 1)[0]
    )
    model = f"{SWIMMERS[1]}/anatomical"
    incoming = tmp_path / "prior-training"
    expected = [f"{model}/ppo/{run}/policy.zip" for run in ("hold-s1", "hold-s2", "recover", "locomote")]
    for name in [
        *expected,
        f"{model}/ppo_screen/other/policy.zip",
        "console.log",
        f"{SWIMMERS[0]}/anatomical/ppo/another/policy.zip",
    ]:
        path = incoming / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    env = dict(os.environ, RUNNER_TEMP=str(tmp_path), SPECIES=SWIMMERS[1], EMBODIMENT="anatomical")
    subprocess.run(["bash", "-c", textwrap.dedent(code)], env=env, check=True)
    logs = tmp_path / "mesozoic-logs"
    assert sorted(p.relative_to(logs).as_posix() for p in logs.rglob("*") if p.is_file()) == sorted(expected)


@pytest.mark.parametrize(
    "settings",
    [
        {"RUN_ID": "../other"},
        {"TRUNK_FROM": "/other"},
        {"RUN_ID": "same", "TRUNK_FROM": "same"},
        {"BEHAVIOR": "hold", "TRUNK_FROM": "other"},
        {"BEHAVIOR": "glide", "TRUNK_FROM": "other"},
    ],
)
def test_named_screen_ids_checked_before_storage(tmp_path, settings):
    from .test_marine_notebook import _select

    ns = dict(repo_root=tmp_path, IN_COLAB=False)
    with pytest.raises(ValueError):
        _select(ns, SPECIES="quetzalcoatlus_northropi", **({"BEHAVIOR": "recover"} | settings))
    assert not (tmp_path / "logs").exists()
