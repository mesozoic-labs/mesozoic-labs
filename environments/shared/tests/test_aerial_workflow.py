"""Exercise the manual Actions entry point without a runner or the train extra."""

import re
import runpy
from unittest.mock import Mock, call

import pytest

from environments.shared.motion import train_aerial
from environments.shared.motion.aerial import Task
from environments.shared.motion.aerial_config import BEHAVIORS, ROLLOUT, SPECIES

from .ci_workflow_helpers import REPOSITORY_ROOT

WORKFLOW = REPOSITORY_ROOT / ".github/workflows/train-aerial.yml"
SCRIPT = REPOSITORY_ROOT / ".github/scripts/train_aerial.py"


def test_manual_form_and_artifact_permissions():
    # Like python-ci.yml checks, use text because the test extra doesn't require a YAML loader.
    workflow = WORKFLOW.read_text(encoding="utf-8")
    triggers = workflow.split("\non:\n")[1].split("\npermissions:")[0]
    assert re.findall(r"^  (\w+):", triggers, re.MULTILINE) == ["workflow_dispatch"]
    assert re.findall(r"^          - (\w+)$", triggers, re.MULTILINE) == [*SPECIES, *BEHAVIORS]
    assert re.findall(r"^        default: (\S+)$", triggers, re.MULTILINE) == [
        SPECIES[0],
        "hold",
        str(ROLLOUT),
        "0",
        "false",
    ]
    assert "permissions:\n  contents: read\n\njobs:" in workflow
    assert "persist-credentials: false" in workflow
    assert "secrets." not in workflow and ": write" not in workflow
    for field in ("species", "behavior", "steps", "seed", "curriculum"):
        assert f"{field.upper()}: ${{{{ inputs.{field} }}}}" in workflow
    assert 'python -m pip install -e ".[train]" -c constraints.txt' in workflow
    assert "PYTHONPATH: ." in workflow and "run: python .github/scripts/train_aerial.py" in workflow
    assert "uses: actions/upload-artifact@" in workflow
    assert "path: ${{ runner.temp }}/aerial" in workflow and "if-no-files-found: error" in workflow


@pytest.fixture
def dispatch(monkeypatch, tmp_path):
    def run(**overrides):
        values = {
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_SHA": "a" * 40,
            "GITHUB_STEP_SUMMARY": str(tmp_path / "step.md"),
            "SPECIES": SPECIES[0],
            "BEHAVIOR": "hold",
            "STEPS": "1600",
            "SEED": "7",
            "CURRICULUM": "false",
        }
        for name, value in (values | overrides).items():
            monkeypatch.setenv(name, value)
        runpy.run_path(str(SCRIPT), run_name="__main__")

    return run


@pytest.mark.parametrize("behavior", BEHAVIORS)
@pytest.mark.parametrize("curriculum", [False, True])
def test_dispatch_uses_only_fresh_local_parents(dispatch, tmp_path, monkeypatch, behavior, curriculum):
    metrics = dict(completed=3, settled=1, trials=4, mean_speed_error_m_s=0.2, mean_course_error_deg=0.6)
    train = Mock(
        return_value={
            "policy": {"summary": dict(metrics, mean_return=23.5)},
            "scripted": {"summary": dict(metrics, mean_return=24.0)},
        }
    )
    monkeypatch.setattr(train_aerial, "train", train)
    dispatch(BEHAVIOR=behavior, CURRICULUM=str(curriculum).lower())
    root = tmp_path / "aerial"
    summary = (root / "summary.md").read_text(encoding="utf-8")
    assert summary == (tmp_path / "step.md").read_text(encoding="utf-8")
    assert "a" * 40 in summary and f"--evaluate aerial/{behavior}" in summary
    expected = []
    for stage in BEHAVIORS if curriculum else (behavior,):
        task = Task(SPECIES[0], stage)
        parent = root / task.parent if curriculum and task.parent else None
        expected.append(call(task, root / stage, steps=1600, seed=7, warm_start=parent))
        assert f"| {stage} | PPO | 3/4 | 1/4 | 23.500" in summary
        assert f"| {stage} | Scripted | 3/4 | 1/4 | 24.000" in summary
        if stage == behavior:
            break
    assert train.call_args_list == expected


@pytest.mark.parametrize(
    "inputs",
    [{"SPECIES": "unknown"}, {"BEHAVIOR": "../other"}, {"STEPS": "801"}, {"SEED": "-1"}, {"CURRICULUM": "maybe"}],
)
def test_invalid_dispatch_fails_before_training(dispatch, inputs, tmp_path):
    with pytest.raises(ValueError):
        dispatch(**inputs)
    assert not (tmp_path / "step.md").exists()
    assert not any(tmp_path.rglob("policy.zip"))
