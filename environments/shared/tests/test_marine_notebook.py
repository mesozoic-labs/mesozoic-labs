"""Exercise the shared SB3 notebook cells without a network, Colab or a training run."""

import ast
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from environments.shared import notebook_runtime
from environments.shared.model_id import ModelId
from environments.shared.motion.swimming import BEHAVIORS, SPECIES
from environments.shared.species_names import curriculum_model_ids, model_ids
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3 import marine_training, saved_reports
from notebook_support.sb3 import session as sb3_session

from .notebook_cells import REPO_ROOT, cell_sources, code_cell, code_cell_sources

NOTEBOOK = REPO_ROOT / "notebooks" / "sb3_training.ipynb"
CONFIG = "ADVANCED ="
SETUP = "setup(repo_root, in_colab=IN_COLAB)"
CONFIRM = "session.configure_form("
OPEN = "session.open_run()"
TRAIN = "session.run_stage(stage)"
REPORT = "session.evaluate(n_episodes=EVAL_EPISODES)"
FINISH = "session.finish()"


def _exec_cell(ns, source, settings):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                node.value = ast.parse(repr(settings.pop(name)), mode="eval").body
    exec(compile(ast.fix_missing_locations(tree), str(NOTEBOOK), "exec"), ns)


def _select(ns, **settings):
    """Use every configuration form, leaving the checkout and installation to the fixture."""
    for source in code_cell_sources(NOTEBOOK)[1:]:
        _exec_cell(ns, source, settings)
        if CONFIRM in source:
            break
        assert ns["session"] is None
    assert not settings
    return ns["session"]


def _run(ns, *markers, **settings):
    """Execute individual actions or a complete section in real notebook order."""
    sources = code_cell_sources(NOTEBOOK)
    for marker in markers:
        if marker in (OPEN, REPORT):
            start = sources.index(code_cell(NOTEBOOK, marker))
            end = sources.index(code_cell(NOTEBOOK, REPORT if marker == OPEN else FINISH))
            for source in sources[start:end]:
                _exec_cell(ns, source, settings)
        else:
            _exec_cell(ns, code_cell(NOTEBOOK, marker), settings)
    assert not settings


def _stub_saved_report(monkeypatch, calls):
    for step in ("display_summary", "validate_report"):
        monkeypatch.setattr(saved_reports, step, lambda *args, step=step, **kwargs: calls.append(step))
    for step in ("plots", "replays"):
        monkeypatch.setattr(saved_reports, step, lambda *args, step=step: calls.append("display_" + step) or ())


def _resolved(driver, stages=("hold",)):
    """Small resolved plan used when the expensive curriculum operations are replaced."""
    driver.manifest = load_stage_manifest(driver.model_id)
    driver.chain = tuple(
        SimpleNamespace(id=name, reference=i, warm_start_from=stages[i - 1] if i else None)
        for i, name in enumerate(stages)
    )
    driver.evaluation_seed = driver.config.seed + 3000
    driver.trunk_dir = None
    driver.stage_configs = {
        i: {
            "curriculum_kwargs": {"timesteps": 1234},
            "env_kwargs": {},
            "ppo_kwargs": {"n_steps": 128},
            "sac_kwargs": {},
        }
        for i in range(len(stages))
    }
    driver.node_handoff = {}
    driver.node_results = {}


def _trained(driver, chain):
    (stage,) = chain
    driver.node_handoff[stage.id] = {
        "model": stage.id,
        "reused": False,
        "decision": "train",
        "run_id": None,
        "vecnorm": "stats.pkl",
    }
    driver.node_results[stage.id] = {"reward": 12.0}


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(sb3_session, "_kernel", sb3_session.Runtime())
    calls = []
    drive = SimpleNamespace(mount=calls.append, flush_and_unmount=lambda: calls.append("flush"))
    runtime = SimpleNamespace(unassign=lambda: calls.append("disconnect"))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive, runtime=runtime))
    monkeypatch.setattr(notebook_runtime, "time", SimpleNamespace(sleep=lambda seconds: None))
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "baseline", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *args, **kwargs: calls.append(args))
    return dict(repo_root=tmp_path, IN_COLAB=True, REPO_REF="main"), calls


def test_one_form_and_workflow_for_every_model():
    import re

    sources = code_cell_sources(NOTEBOOK)
    assert sources[0] == code_cell(NOTEBOOK, SETUP)
    # Colab should show the executable steps directly, reserving forms for user settings.
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] == "code" and "# @param" not in "".join(cell["source"]):
            assert cell["metadata"].get("cellView") != "form"
            assert not cell["source"][0].startswith("# @title ")
    text = "\n".join(cell_sources(NOTEBOOK))
    assert re.findall(r"^## (\d+)\.", text, re.MULTILINE) == list("123456789")
    assert not re.search(r"marine|swim|land.training|TRAINING_PATH", text, re.IGNORECASE)
    for source in sources[1:]:
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.If, ast.IfExp, ast.While)):
                assert not any(name in ast.unparse(node.test).lower() for name in ("species", "embodiment", "model_id"))
        if CONFIG not in source:
            assert all(species not in source for species in SPECIES)
    assert "for stage in PLAN:" in code_cell(NOTEBOOK, TRAIN)
    assert "env.step(action)" in code_cell(NOTEBOOK, "session.make_env()")
    assert all(
        marker in source
        for source, marker in zip(
            sources[-5:], [REPORT, "session.plots()", "session.replays()", "session.verify()", FINISH], strict=True
        )
    )
    config = code_cell(NOTEBOOK, CONFIG)
    params = [line.split()[0] for line in config.splitlines() if "# @param" in line]
    fields = re.findall(r"^(\w+) = .*# @param", text, re.MULTILINE)
    for name in (
        "TOTAL_TIMESTEPS",
        "STAGE_OVERRIDE",
        "CHECKPOINT_PATH",
        "CHECKPOINT_EVERY",
        "EVAL_FREQ",
        "EVAL_WORKERS",
        "RUN_KIND",
    ):
        assert fields.count(name) == 1
    assert set(fields).isdisjoint(
        {
            "QUICK_TEST",
            "MANUAL_NODE",
            "MANUAL_LOAD_PATH",
            "RESUME_STAGE",
            "DECISIONS",
            "MANUAL_TIMESTEPS",
            "WORKERS",
            "CHECKPOINT",
        }
    )
    assert 'RUN_KIND = "certify"  # @param ["certify", "screen", "quick_test"]' in text
    assert params[:3] == ["SPECIES", "EMBODIMENT", "BEHAVIOR"]

    def choices(name):
        line = next(line for line in config.splitlines() if line.startswith(f"{name} ="))
        return json.JSONDecoder().raw_decode(line.split("# @param ")[1])[0]

    assert set(choices("SPECIES")) == {model.species for model in model_ids()}
    assert set(choices("EMBODIMENT")) == {model.embodiment for model in curriculum_model_ids()}
    assert set(choices("BEHAVIOR")) == set(BEHAVIORS) | {"glide"}


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize(("budget", "expected"), [("", 11_000_000), (" 65536 ", 65_536), (1024, 1024)])
def test_shared_budget_reaches_the_plan_and_the_trainer(notebook, species, budget, expected):
    ns, calls = notebook
    _select(ns, RUN_KIND="screen", SPECIES=species, TOTAL_TIMESTEPS=budget, USE_GOOGLE_DRIVE=False)
    _run(ns, OPEN)
    (stage,) = ns["PLAN"]
    assert (stage.budget, stage.unit) == (expected, "timesteps")
    [(_, _, args)] = calls
    assert args[args.index("--timesteps") + 1] == str(expected)
    assert args[args.index("--checkpoint-every") + 1] == "16384"


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_default_swimmer_preflight_requires_the_previous_pass(notebook, species, behavior):
    from notebook_support.sb3 import marine_curriculum

    ns, calls = notebook
    session = _select(ns, SPECIES=species, BEHAVIOR=behavior, MODE="preflight", USE_GOOGLE_DRIVE=False)
    assert session.config.run_kind == "certify"
    prior = marine_curriculum.predecessor(behavior)
    if prior:
        with pytest.raises(ValueError, match=f"certified {prior}"):
            _run(ns, OPEN)
    else:
        _run(ns, OPEN)
        (stage,) = ns["PLAN"]
        assert (stage.id, stage.parent, stage.gate) == (behavior, None, marine_curriculum.GATE_KIND)
    assert session.run_dir is None and not calls and not list(ns["repo_root"].iterdir())


@pytest.mark.parametrize(
    "settings",
    [
        {"MODE": "resume", "CHECKPOINT_PATH": "hold.zip"},
        {"CHECKPOINT_PATH": "hold.zip"},
        {"ADVANCED": {"allow_plant_change": True}},
        {"RETRAIN_FROM": "hold"},
        {"TRUNK_FROM": "../ppo_screen/stale"},
        {"TRUNK_FROM": ""},
        {"EVAL_SEEDS": "8810 98"},
    ],
)
def test_swimmer_certification_refuses_bypasses_before_storage(notebook, settings):
    ns, calls = notebook
    with pytest.raises(ValueError):
        _select(ns, SPECIES=SPECIES[0], BEHAVIOR="recover", **settings)
    assert not calls and ns["session"].config is None


@pytest.mark.parametrize("passed", [True, False])
def test_verified_parent_reaches_notebook_training_and_reports(notebook, monkeypatch, passed):
    from zipfile import ZipFile

    from notebook_support.sb3 import marine_curriculum

    ns, calls = notebook
    model = ModelId(SPECIES[0], "anatomical")
    tree = model.path(ns["repo_root"] / "logs") / "ppo"
    source = tree / "prior"
    source.mkdir(parents=True)
    with ZipFile(source / "policy.zip", "w") as archive:
        archive.writestr("data", json.dumps({"n_steps": 1024}))

    def resolve(log_base, config):
        assert log_base == ns["repo_root"] / "logs" and config.trunk_from == "prior"
        return source

    def check(root, config, **kwargs):
        assert config.checkpoint_path == str(source / "policy.zip")
        assert config.run_kind == "screen" and not config.run_id and config.trunk_from == "auto"
        return {"recovery_force_n": 1}

    def train(root, log_base, config, *, parent, in_colab, on_progress):
        assert config.run_kind == "certify" and config.run_id == "child" and parent == source
        assert in_colab and callable(on_progress)
        run = tree / config.run_id
        reports = run / "reports"
        reports.mkdir(parents=True)
        identity = {**model.record(), "behavior": "recover", "run_kind": "certify"}
        (run / "certification.json").write_text(json.dumps({**identity, "passed": passed}))
        (run / "progress.json").write_text(json.dumps({"total_decisions": 5120}))
        selected = {"checkpoint": "policy.zip"} if passed else None
        (reports / "summary.json").write_text(json.dumps({**identity, "selected": selected}))
        (reports / "summary.md").write_text("Recorded verdict")
        stage = marine_curriculum.stage_dir(run, config.behavior)
        for path in [stage / "reports/learning.png", stage / "evaluation/policy-1.png"]:
            path.parent.mkdir(parents=True)
            path.touch()
        return run

    monkeypatch.setattr(marine_curriculum, "resolve", resolve)
    monkeypatch.setattr(marine_training, "preflight", check)
    monkeypatch.setattr(marine_curriculum, "train", train)
    status = "provisional" if passed else "failed"
    monkeypatch.setattr(marine_curriculum, "verify", lambda *args: {"passed": passed, "certification_status": status})
    session = _select(
        ns, SPECIES=model.species, BEHAVIOR="recover", RUN_ID="child", TRUNK_FROM="prior", USE_GOOGLE_DRIVE=False
    )
    session.display_inline = False
    _run(ns, OPEN, REPORT)
    (stage,) = ns["PLAN"]
    assert (stage.id, stage.parent, stage.gate) == ("recover", "hold", marine_curriculum.GATE_KIND)
    assert ns["CHECKPOINT_SOURCES"] == {"recover": {"prerequisite": source}}
    assert ns["RECIPES"]["recover"]["rollout_steps"] == 1024
    assert ns["STAGE_RESULTS"]["recover"]["source_run"] == "prior"
    assert ns["STAGE_RESULTS"]["recover"]["checkpoint"] == (str(tree / "child/policy.zip") if passed else None)
    assert ns["STAGE_METRICS"]["recover"]["certification_status"] == status
    assert ns["EVALUATION"]["metrics"]["certification_status"] == status
    assert [plot.path.name for plot in ns["plots"]] == ["learning.png"]
    assert [trial.path.name for trial in ns["replays"]] == ["policy-1.png"]
    assert not calls and session.runtime.vm_disk


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_screen_form_and_standalone_cli_launch_identical_runs(notebook, species, behavior, monkeypatch):
    from unittest.mock import Mock

    from environments.shared.motion import train_marine

    ns, calls = notebook
    _select(ns, RUN_KIND="screen", SPECIES=species, BEHAVIOR=behavior, USE_GOOGLE_DRIVE=False)
    _run(ns, OPEN)
    (stage,) = ns["PLAN"]
    assert stage.budget == (11_000_000 if behavior == "hold" else 5120)
    [(root, _, args)] = calls

    def parsed(directory, options):
        train = Mock(return_value=directory / "policy.zip")
        screen = Mock(return_value={"policy": {"passed_both": 0}, "total_decisions": 8})
        monkeypatch.setattr(train_marine, "train", train)
        monkeypatch.setattr(train_marine, "screen", screen)
        monkeypatch.setattr(train_marine.Task, "report", Mock(return_value={"selected": None}))
        train_marine.main(["--output", str(directory), *options])
        # Exclude only the output path, its callback and its on-disk cache.
        return (
            train.call_args.args[1:],
            {k: v for k, v in train.call_args.kwargs.items() if k != "on_checkpoint"},
            {k: v for k, v in screen.call_args.kwargs.items() if k != "zero_cache"},
        )

    assert parsed(root / "notebook", args) == parsed(root / "cli", [species, "--behavior", behavior])


@pytest.mark.parametrize(
    "settings",
    [{"TOTAL_TIMESTEPS": value} for value in ("-5", "0", "1.5", "nan", False, 1.5, -1)]
    + [
        {"TOTAL_TIMESTEPS": "1", "RUN_KIND": "quick_test"},
        {"SPECIES": SPECIES[0], "TOTAL_TIMESTEPS": "0"},
        {"SPECIES": SPECIES[0], "TOTAL_TIMESTEPS": "123", "ADVANCED": {"decisions": 512}},
        {"MODE": "manual", "TOTAL_TIMESTEPS": "123", "ADVANCED": {"manual_timesteps": 512}},
    ],
)
def test_bad_budgets_are_rejected_before_opening_storage(notebook, settings):
    ns, calls = notebook
    with pytest.raises(ValueError, match="TOTAL_TIMESTEPS"):
        _select(ns, **settings)
    assert not calls and ns["session"].config is None


def test_current_advanced_budget_reaches_staged_training(notebook):
    ns, _ = notebook
    session = _select(ns, ADVANCED={"total_timesteps": 65_536})
    assert session.config.total_timesteps == 65_536


@pytest.mark.parametrize(
    "settings,field",
    [
        ({"STAGE_OVERRIDE": "hold"}, "STAGE_OVERRIDE"),
        ({"MODE": "manual", "STAGE_OVERRIDE": "missing"}, "STAGE_OVERRIDE"),
        ({"MODE": "manual", "CHECKPOINT_PATH": ".zip"}, "CHECKPOINT_PATH"),
        ({"MODE": "resume", "RUN_ID": "original", "STAGE_OVERRIDE": "locomote"}, "STAGE_OVERRIDE"),
        (
            {"SPECIES": SPECIES[0], "STAGE_OVERRIDE": "hold", "MODE": "resume", "CHECKPOINT_PATH": "hold.zip"},
            "STAGE_OVERRIDE",
        ),
        ({"CHECKPOINT_PATH": "hold.zip"}, "CHECKPOINT_PATH"),
        ({"CHECKPOINT_EVERY": "0"}, "CHECKPOINT_EVERY"),
        ({"CHECKPOINT_EVERY": True}, "CHECKPOINT_EVERY"),
        ({"CHECKPOINT_EVERY": "5.5"}, "CHECKPOINT_EVERY"),
        ({"SPECIES": SPECIES[0], "CHECKPOINT_EVERY": -1}, "CHECKPOINT_EVERY"),
        ({"EVAL_FREQ": True}, "EVAL_FREQ"),
        ({"EVAL_FREQ": "1.5"}, "EVAL_FREQ"),
        ({"EVAL_FREQ": "0"}, "EVAL_FREQ"),
        ({"SPECIES": SPECIES[0], "EVAL_FREQ": "50000", "CHECKPOINT_EVERY": "20000"}, "EVAL_FREQ"),
        ({"SPECIES": SPECIES[0], "EVAL_WORKERS": 0}, "EVAL_WORKERS"),
        ({"SPECIES": SPECIES[0], "RUN_KIND": "quick_test"}, "RUN_KIND"),
        ({"RUN_KIND": "misspelled"}, "RUN_KIND"),
        ({"REPLAY_DASHBOARD": "False"}, "REPLAY_DASHBOARD"),
        ({"ADVANCED": {"allow_plant_change": True}}, "ALLOW_PLANT_CHANGE"),
    ],
)
def test_invalid_shared_controls_fail_before_drive(notebook, settings, field):
    ns, calls = notebook
    with pytest.raises(ValueError, match=field):
        _select(ns, **settings)
    assert ns["session"].config is None and not calls


def test_run_kind_selects_isolated_quick_test(notebook):
    from notebook_support.sb3.curriculum import Curriculum

    ns, calls = notebook
    session = _select(ns, RUN_KIND="quick_test")
    assert session.config.quick_test
    assert Curriculum(session).node_budget(1) == 50_000
    assert session.config.checkpoint_interval == 10_000
    assert _select(ns, RUN_KIND="quick_test", CHECKPOINT_EVERY="20000").config.checkpoint_interval == 20_000
    assert _select(ns, RUN_KIND="certify", CHECKPOINT_EVERY="").config.checkpoint_interval == 100_000
    session = _select(ns, RUN_KIND="screen", CHECKPOINT_EVERY=" 16384 ")
    assert not session.config.quick_test
    assert session.config.checkpoint_interval == 16_384
    assert not calls


@pytest.mark.parametrize(
    "name",
    [
        "quick_test",
        "decisions",
        "checkpoint",
        "workers",
        "manual_node",
        "manual_load_path",
        "manual_timesteps",
        "resume_stage",
        "repair_media",
        "publish_run",
    ],
)
def test_retired_options_never_change_run_kind_budget_or_action(notebook, name):
    ns, calls = notebook
    with pytest.raises(ValueError, match=f"Unsupported settings {name}"):
        _select(ns, ADVANCED={name: 512 if name == "decisions" else True})
    assert ns["session"].config is None
    assert not calls


def test_old_notebook_form_fails_before_training_or_storage(notebook):
    ns, calls = notebook
    session = _select(ns)
    with pytest.raises(ValueError, match="notebook matching this checkout"):
        session.configure_form(
            {},
            species="compsognathus_longipes",
            embodiment="robot",
            quick_test=False,
            decisions=512,
            checkpoint_every=16_384,
            workers=2,
            checkpoint="",
        )
    assert session.config is None
    assert not calls


@pytest.mark.parametrize("path", ["folder/my model.zip", "folder/my model"])
def test_manual_stage_and_checkpoint_accept_stems_and_archive_paths(notebook, path):
    ns, calls = notebook
    session = _select(ns, MODE="manual", BEHAVIOR="locomote", STAGE_OVERRIDE=" 1 ", CHECKPOINT_PATH=path)
    assert session.config.stage_override == 1
    assert session.config.checkpoint_path == "folder/my model"
    assert not calls


@pytest.mark.parametrize("model", curriculum_model_ids(), ids=str)
def test_every_land_model_supports_the_shared_behavior_menu(notebook, model):
    ns, calls = notebook
    for behavior in BEHAVIORS:
        selection = dict(SPECIES=model.species, EMBODIMENT=model.embodiment, BEHAVIOR=behavior)
        session = _select(ns, TOTAL_TIMESTEPS="65536", **selection)
        assert session.config.total_timesteps == 65_536
        assert session.model_id == model and session.species_config is not None
    assert not calls


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize(
    "override",
    [
        {"EMBODIMENT": "robot"},
        {"BEHAVIOR": "unknown"},
        {"BEHAVIOR": "follow"},  # Only curriculum manifests support this alias.
        {"ALGORITHM": "sac"},
        {"CRITIC_PHASE": True},
        {"ADVANCED": {"critic_phase": True}},
    ],
)
def test_failed_reselection_cannot_launch_the_last_model(notebook, species, override):
    ns, calls = notebook
    _select(ns, RUN_KIND="screen", SPECIES=species, USE_GOOGLE_DRIVE=False)
    _run(ns, OPEN)
    assert ns["session"].run_dir is not None
    with pytest.raises(ValueError):
        _select(ns, SPECIES=species, **override)
    assert ns["session"].run_dir is None
    with pytest.raises(RuntimeError):
        _run(ns, OPEN)
    with pytest.raises(RuntimeError):
        _run(ns, REPORT)
    assert len(calls) == 1


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_launch_maps_all_free_swimming_tasks_and_protects_vm_results(notebook, species, behavior):
    ns, calls = notebook
    session = _select(
        ns,
        RUN_KIND="screen",
        SPECIES=species,
        BEHAVIOR=behavior,
        USE_GOOGLE_DRIVE=False,
        SEED=123,
        CHECKPOINT_PATH="/path with spaces/model.zip",
        TOTAL_TIMESTEPS="0",
    )
    assert session.model_id == ModelId(species, "anatomical") and session.species_config is None
    _run(ns, OPEN)
    [(root, output, args)] = calls
    assert output.parent == root / "logs" / species / "anatomical" / "ppo_screen" and root == ns["repo_root"]
    assert output == session.run_dir and args[:3] == [species, "--behavior", behavior]
    assert args[args.index("--timesteps") + 1] == "0" and "--record-forces" in args
    assert args[args.index("--seed") + 1] == "123"
    assert args[args.index("--checkpoint") + 1] == "/path with spaces/model.zip"
    assert session.runtime.vm_disk
    assert not list(root.iterdir())


@pytest.mark.parametrize("allow", [False, True])
def test_plant_change_override_reaches_the_swimming_trainer_only_when_set(notebook, allow):
    ns, calls = notebook
    advanced = {"allow_plant_change": True} if allow else {}
    _select(
        ns,
        RUN_KIND="screen",
        SPECIES=SPECIES[1],
        CHECKPOINT_PATH="/saved/policy.zip",
        USE_GOOGLE_DRIVE=False,
        ADVANCED=advanced,
    )
    _run(ns, OPEN)
    [(_, _, args)] = calls
    assert ("--allow-plant-change" in args) is allow


def _save_screen(root, species, behavior):
    reports = root / "reports"
    reports.mkdir(parents=True)
    (reports / "summary.md").write_text("saved screen")
    (reports / "report.png").touch()
    (root / "screen.json").write_text(json.dumps({"species": species, "behavior": behavior}))


def test_view_rechecks_identity_without_launch_or_disconnect(notebook, monkeypatch):
    ns, calls = notebook
    root = ns["repo_root"]
    _save_screen(root, SPECIES[0], "hold")
    shown = []
    display = SimpleNamespace(
        display=lambda value, **kwargs: shown.append(value), Image=lambda filename, width: filename
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    selection = dict(MODE="view", REPORT_DIR=str(root), USE_GOOGLE_DRIVE=False)
    _select(ns, SPECIES=SPECIES[0], **selection)
    _run(ns, OPEN, REPORT, FINISH)
    assert shown == [{"text/markdown": "saved screen"}, str(root / "reports" / "report.png")]
    _select(ns, SPECIES=SPECIES[1], **selection)
    with pytest.raises(ValueError, match="report is for"):
        _run(ns, OPEN)
    with pytest.raises(RuntimeError):
        _run(ns, REPORT)
    assert not calls and len(shown) == 2


@pytest.mark.parametrize("auto", [False, True])
def test_drive_disconnect_only_after_reporting(notebook, monkeypatch, auto):
    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    session = _select(ns, RUN_KIND="screen", SPECIES=SPECIES[1], AUTO_DISCONNECT=auto)
    _run(ns, OPEN)
    assert calls[0] == "/content/drive" and len(calls) == 2
    assert session.run_dir.is_relative_to(
        f"/content/drive/MyDrive/mesozoic-labs/logs/{SPECIES[1]}/anatomical/ppo_screen"
    )
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    _run(ns, REPORT, FINISH, FINISH)
    assert calls[2:] == ["display_summary", "display_plots", "display_replays", "validate_report"] + (
        ["flush", "disconnect"] if auto else []
    )


def test_drive_mount_failure_cannot_silently_train_on_the_vm(notebook, monkeypatch):
    ns, calls = notebook
    session = _select(ns, SPECIES=SPECIES[1])

    def fail_mount(path):
        raise OSError("Drive unavailable")

    monkeypatch.setattr(sys.modules["google.colab"].drive, "mount", fail_mount)
    with pytest.raises(OSError, match="Drive unavailable"):
        _run(ns, OPEN)
    assert session.run_dir is None and not calls and not list(ns["repo_root"].iterdir())


def test_failed_rerun_invalidates_the_previous_report(notebook, monkeypatch):
    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    session = _select(ns, RUN_KIND="screen", SPECIES=SPECIES[0])
    _run(ns, OPEN, REPORT)

    def fail(*args, **kwargs):
        raise RuntimeError("trainer failed")

    monkeypatch.setattr(marine_training, "run_swimming", fail)
    with pytest.raises(RuntimeError, match="trainer failed"):
        _run(ns, OPEN)
    assert session.run_dir is None
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    with pytest.raises(RuntimeError, match="Run the selected task"):
        _run(ns, REPORT)
    assert calls.count("display_summary") == 1 and "disconnect" not in calls


def test_switching_to_robot_curriculum_keeps_earlier_local_results(notebook, monkeypatch):
    from notebook_support.sb3.curriculum import Curriculum

    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    _select(ns, RUN_KIND="screen", SPECIES=SPECIES[0], USE_GOOGLE_DRIVE=False)
    _run(ns, OPEN, REPORT, FINISH)

    def open_run(curriculum):
        calls.append(curriculum.model_id)
        assert curriculum.config.use_google_drive
        curriculum.run_dir = curriculum.repo_root / "robot"

    monkeypatch.setattr(Curriculum, "open_run", open_run)
    monkeypatch.setattr(Curriculum, "resolve", _resolved)
    monkeypatch.setattr(Curriculum, "train_chain", _trained)
    for step in ("preflight", "baseline", "prepare_trainer", "prepare_plots", "evaluate_target", "plots", "replays"):
        monkeypatch.setattr(Curriculum, step, lambda driver, *args: ())
    monkeypatch.setattr(Curriculum, "verify_bundle", lambda driver: calls.append("robot report"))
    session = _select(ns, SPECIES="triceratops_horridus", EMBODIMENT="robot")
    assert session.run_dir is None
    _run(ns, OPEN, REPORT, FINISH)
    assert session.runtime.vm_disk and session.run_dir == ns["repo_root"] / "robot"
    assert calls[1:] == [
        "display_summary",
        "display_plots",
        "display_replays",
        "validate_report",
        ModelId("triceratops_horridus", "robot"),
        "robot report",
    ]
    assert "disconnect" not in calls and "flush" not in calls


def test_colab_adds_only_missing_marine_assets_to_the_existing_checkout(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True)

    git("init", "-q")
    for path in (
        "notebooks/keep",
        "environments/keep",
        "environments/shared/motion/still_seawater.xml",
        "environments/shared/motion/train_marine.py",
        "environments/nanaimoteuthis_haggarti/anatomical/assets/nanaimoteuthis_haggarti_anatomical.xml",
        "environments/keuppia_levante/anatomical/swim.py",
        "environments/keuppia_levante/anatomical/assets/keuppia_levante_anatomical.xml",
        "excluded/other",
    ):
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch()
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    git("sparse-checkout", "init", "--cone")
    git("sparse-checkout", "set", "notebooks", "environments/shared")
    marker = tmp_path / "notebooks/keep"
    marker.write_text("local edit")
    with pytest.raises(RuntimeError, match="Missing swimmer files"):
        marine_training.ensure_sources(tmp_path, in_colab=False, species=SPECIES[0])
    for species in SPECIES:
        marine_training.ensure_sources(tmp_path, in_colab=True, species=species)
        assert ModelId(species, "anatomical").asset_path(tmp_path / "environments").is_file()
        assert (tmp_path / "environments/shared/motion/still_seawater.xml").is_file()
        assert marker.read_text() == "local edit" and (tmp_path / "environments/keep").exists()
        assert not (tmp_path / "excluded/other").exists()


_SPARSE_SCREEN = """
import json, sys
from pathlib import Path

from environments.nanaimoteuthis_haggarti.anatomical.hold import FinHoldEnv
from environments.shared.motion import zero_cache
from environments.shared.motion.train_marine import Task

assert Path(zero_cache.__file__).resolve().is_relative_to(Path.cwd().resolve())
FinHoldEnv.max_steps = 5
cache, output = zero_cache.ZeroCache(Path(sys.argv[1])), Path(sys.argv[2])
pairs = [cache.pair(9001, output / name, task=Task(), record_forces=False) for name in ("first", "second")]
print(json.dumps([pairs[0] == pairs[1], len(list(cache.directory.iterdir()))]))
"""


def test_a_fin_run_caches_its_neutral_pairs_in_a_sparse_colab_checkout(tmp_path):
    """Colab's checkout gains only the fin swimmer's folders, so its screens must not read Keuppia's files."""
    import shutil

    checkout = tmp_path / "checkout"

    def git(*args):
        subprocess.run(["git", *args], cwd=checkout, check=True, capture_output=True)

    # Exercise a minimal checkout with the common helpers and no other species.
    ignore = shutil.ignore_patterns("__pycache__", "tests")
    for folder in ("configs", "environments/shared", *(f"environments/{name}" for name in SPECIES)):
        shutil.copytree(REPO_ROOT / folder, checkout / folder, ignore=ignore)
    shutil.copyfile(REPO_ROOT / "environments/__init__.py", checkout / "environments/__init__.py")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    git("sparse-checkout", "init", "--cone")
    git("sparse-checkout", "set", "environments/shared", "configs")
    assert not (checkout / "environments" / SPECIES[0]).exists()

    marine_training.ensure_sources(checkout, in_colab=True, species=SPECIES[0])
    assert (checkout / "environments/shared/motion/zero_cache.py").is_file()
    assert not (checkout / "environments/keuppia_levante/anatomical").exists()
    result = subprocess.run(
        [sys.executable, "-c", _SPARSE_SCREEN, str(tmp_path / "zero_cache"), str(tmp_path / "evaluation")],
        cwd=checkout,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [True, 1]


@pytest.mark.parametrize("report_error", [False, True])
def test_run_all_orders_the_curriculum_and_only_disconnects_after_bundle_verification(
    notebook, monkeypatch, report_error
):
    """Run the default cells and both dispatch methods, substituting only the expensive stages."""
    from notebook_support.sb3.curriculum import Curriculum

    ns, calls = notebook

    def open_run(driver):
        calls.append("storage")
        driver.run_dir = driver.repo_root / "run"

    monkeypatch.setattr(Curriculum, "open_run", open_run)
    stages = [
        "resolve",
        "preflight",
        "baseline",
        "prepare_trainer",
        "prepare_plots",
        "train_chain",
        "evaluate_target",
        "plots",
        "replays",
        "verify_bundle",
    ]

    def record(step):
        def execute(driver, *args):
            calls.append(step)
            if step == "resolve":
                _resolved(driver)
            if step == "train_chain":
                _trained(driver, *args)
            if step in ("plots", "replays"):
                return ()
            if step == "verify_bundle" and report_error:
                raise RuntimeError("bundle incomplete")

        return execute

    for stage in stages:
        monkeypatch.setattr(Curriculum, stage, record(stage))
    _select(ns)
    if report_error:
        with pytest.raises(RuntimeError, match="bundle incomplete"):
            _run(ns, OPEN, REPORT, FINISH)
        with pytest.raises(RuntimeError, match="Review results"):
            _run(ns, FINISH)
        assert calls == ["storage", *stages]
    else:
        _run(ns, OPEN, REPORT, FINISH)
        assert calls == ["storage", *stages, "flush", "disconnect"]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("preflight", ["open_run", "resolve", "preflight", "baseline"]),
        ("repair", ["open_run", "resolve", "prepare_trainer", "repair"]),
        ("publish", ["open_run", "resolve", "prepare_trainer", "publish"]),
        ("manual", ["open_run", "resolve", "preflight", "baseline", "prepare_trainer", "manual"]),
        (
            "resume",
            [
                "open_run",
                "resolve",
                "preflight",
                "baseline",
                "prepare_trainer",
                "prepare_plots",
                "resume",
                "train_chain",
                "evaluate_target",
                "plots",
                "replays",
                "verify_bundle",
                "flush",
                "disconnect",
            ],
        ),
    ],
)
def test_all_sections_respect_selected_mode(notebook, monkeypatch, mode, expected):
    """Run all action cells in order with the form values an operator would select."""
    from environments.shared.replay_settings import REPLAY_DASHBOARD_ENV, replay_dashboard_enabled
    from notebook_support.sb3.curriculum import Curriculum

    monkeypatch.setenv(REPLAY_DASHBOARD_ENV, "1")
    ns, calls = notebook
    captured = {}

    def record(name):
        def step(driver, *args):
            if name in ("train_chain", "repair", "manual"):
                assert not replay_dashboard_enabled()
            if name == "resolve":
                _resolved(driver)
            if name == "train_chain":
                _trained(driver, *args)
            driver.run_dir = ns["repo_root"] / "selected"
            calls.append(name)
            captured[name] = driver.config
            if name in ("plots", "replays"):
                return ()

        return step

    for method in (
        "open_run",
        "resolve",
        "preflight",
        "baseline",
        "prepare_trainer",
        "prepare_plots",
        "resume",
        "train_chain",
        "repair",
        "publish",
        "manual",
        "evaluate_target",
        "plots",
        "replays",
        "verify_bundle",
    ):
        monkeypatch.setattr(Curriculum, method, record(method))
    _select(
        ns,
        MODE=mode,
        REPLAY_DASHBOARD=False,
        RUN_ID="selected",
        BEHAVIOR="locomote",
        N_ENVS=2,
        RUN_KIND="screen",
        TOTAL_TIMESTEPS="128" if mode == "manual" else "",
        STAGE_OVERRIDE={"resume": "1", "manual": "hold"}.get(mode, ""),
        CHECKPOINT_PATH="model.zip" if mode == "manual" else "",
    )
    _run(
        ns,
        OPEN,
        REPORT,
        FINISH,
        MANUAL_VECNORM_PATH="norm.pkl",
        MANUAL_LOAD_MODE="resume_same_stage",
    )
    assert replay_dashboard_enabled(), "a session override must not leak into the next run"
    assert calls == expected
    assert captured["resolve"].n_envs == 2 and captured["resolve"].run_kind == "screen"
    if mode == "resume":
        assert captured["resume"].stage_override == 1
    if mode == "manual":
        config = captured["manual"]
        assert (config.stage_override, config.total_timesteps) == ("hold", 128)
        assert (config.checkpoint_path, config.manual_vecnorm_path) == ("model", "norm.pkl")
        assert config.manual_load_mode == "resume_same_stage"


@pytest.mark.parametrize("mode", ["repair", "publish", "resume"])
def test_existing_run_actions_never_create_a_missing_run(notebook, mode):
    ns, calls = notebook
    ns["IN_COLAB"] = False
    _select(ns, MODE=mode, RUN_ID="mistyped", USE_GOOGLE_DRIVE=False)
    with pytest.raises(ValueError, match="existing RUN_ID"):
        _run(ns, OPEN)
    assert not calls and not list(ns["repo_root"].iterdir())


def test_checkpoint_resume_and_independent_report_cells(notebook, monkeypatch):
    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    _select(
        ns,
        RUN_KIND="screen",
        SPECIES=SPECIES[1],
        MODE="resume",
        CHECKPOINT_PATH="/saved/policy.zip",
        TOTAL_TIMESTEPS="2048",
        EVAL_SEEDS="100 101",
        EVAL_WORKERS=1,
        CHECKPOINT_EVERY="512",
        RECORD_FORCES=False,
        USE_GOOGLE_DRIVE=False,
    )
    with pytest.raises(RuntimeError, match="preceding sections"):
        _run(ns, TRAIN)
    _run(ns, OPEN)
    assert len(calls) == 1
    _, _, args = calls[0]
    assert args[args.index("--timesteps") + 1] == "2048"
    assert args[args.index("--checkpoint") + 1] == "/saved/policy.zip"
    assert args[args.index("--checkpoint-every") + 1] == "512"
    assert args[args.index("--workers") + 1] == "1"
    assert "--no-record-forces" in args
    with pytest.raises(RuntimeError, match="preceding sections"):
        _run(ns, TRAIN)
    _run(ns, "session.replays()", "session.plots()", "session.plots()", "session.verify()", FINISH)
    assert calls[1:] == ["display_replays", "display_plots", "display_plots", "validate_report"]


def test_preflight_never_launches_trainer_or_disconnects(notebook, monkeypatch):
    ns, calls = notebook
    monkeypatch.setattr(marine_training, "preflight", lambda root, config, **kw: calls.append("checked"))
    monkeypatch.setattr(marine_training, "baseline", lambda config: calls.append("baseline"))
    _select(ns, MODE="preflight", SPECIES=SPECIES[1])
    _run(ns, OPEN, REPORT, FINISH)
    assert calls == ["/content/drive", "checked", "baseline"]


def test_advanced_settings_cannot_override_the_selected_action_or_drive(notebook):
    ns, calls = notebook
    for override in ({"mode": "train"}, {"use_google_drive": False}, {"auto_disconnect": True}):
        with pytest.raises(ValueError, match="basic settings"):
            _select(ns, MODE="view", REPORT_DIR="/saved", ADVANCED=override)
        with pytest.raises(RuntimeError, match="Configure a valid"):
            _run(ns, OPEN)
    assert not calls


def test_stage_loop_keeps_real_order_and_does_not_finish_after_a_partial_run(notebook, monkeypatch):
    from notebook_support.sb3.curriculum import Curriculum

    ns, calls = notebook
    monkeypatch.setattr(Curriculum, "open_run", lambda driver: setattr(driver, "run_dir", driver.repo_root / "run"))
    monkeypatch.setattr(Curriculum, "resolve", lambda driver: _resolved(driver, ("hold", "locomote")))
    for method in ("preflight", "baseline", "prepare_trainer", "prepare_plots"):
        monkeypatch.setattr(Curriculum, method, lambda driver: None)

    def execute(driver, chain):
        (node,) = chain
        calls.append(node.id)
        if node.id == "locomote":
            assert driver.node_handoff["hold"]["model"] == "hold"
            raise RuntimeError("stage evaluation failed")
        _trained(driver, chain)
        driver.node_handoff["hold"].update(reused=True, decision="reuse", run_id="previous")

    monkeypatch.setattr(Curriculum, "train_chain", execute)
    session = _select(ns, BEHAVIOR="locomote")
    with pytest.raises(RuntimeError, match="stage evaluation failed"):
        _run(ns, OPEN)
    assert [(stage.id, stage.parent, stage.budget) for stage in ns["PLAN"]] == [
        ("hold", None, 1234),
        ("locomote", "hold", 1234),
    ]
    assert ns["STAGE_RESULTS"] == {
        "hold": {
            "checkpoint": "hold.zip",
            "reused": True,
            "metrics": {"reward": 12.0},
            "decision": "reuse",
            "source_run": "previous",
            "normalization": "stats.pkl",
        }
    }
    assert session.run_dir is None
    with pytest.raises(RuntimeError, match="preceding sections"):
        _run(ns, TRAIN)
    with pytest.raises(RuntimeError, match="Run the selected task"):
        _run(ns, REPORT)
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    assert calls == ["hold", "locomote"]


def test_probe_exposes_transitions_and_closes_its_own_env(notebook, monkeypatch):
    import numpy as np

    ns, calls = notebook
    session = _select(ns, MODE="preflight", SPECIES=SPECIES[0], SEED=124)
    monkeypatch.setattr(marine_training, "baseline", lambda config: {"seed": config.seed, "reward": 1.0})

    class Probe:
        action_space = SimpleNamespace(shape=(3,), dtype=np.float32)

        def reset(self, seed):
            calls.append(seed)
            return np.ones(2), {}

        def step(self, action):
            assert action.dtype == np.float32 and action.tolist() == [0, 0, 0]
            return np.ones(2), 0.5, False, True, {"error": 0.25}

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(session, "make_env", Probe)
    _run(ns, OPEN, PROBE_STEPS=10)
    assert ns["BASELINE"] == {"seed": 124, "reward": 1.0}
    assert ns["rollout"] == [{"step": 1, "reward": 0.5, "info": {"error": 0.25}}]
    _run(ns, "session.make_env()", PROBE_STEPS=0)
    assert not ns["rollout"] and calls == ["/content/drive", 124, "closed"]


def test_selective_report_cells_run_without_training_or_reopening_a_policy(notebook, monkeypatch):
    ns, calls = notebook
    root = ns["repo_root"]
    _save_screen(root, SPECIES[0], "hold")
    (root / "reports" / "learning.png").touch()
    (root / "evaluation").mkdir()
    for name in ("policy-1.png", "policy-2.png", "policy-3.png"):
        (root / "evaluation" / name).touch()
    monkeypatch.setattr(saved_reports, "_show_file", lambda path: calls.append(path.name))
    session = _select(ns, SPECIES=SPECIES[0], MODE="view", REPORT_DIR=str(root))
    _run(ns, OPEN, PROBE_STEPS=10)
    with pytest.raises(RuntimeError, match="preflight"):
        session.make_env()
    _run(ns, "session.plots()", PLOT_FILTER="Learn")
    _run(ns, "session.replays()", REPLAY_FILTER="policy", REPLAY_LIMIT=1)
    _run(ns, "session.replays()", REPLAY_FILTER="3.png")
    assert len(ns["plots"]) == 2 and len(ns["replays"]) == 3
    assert ns["rollout"] == [] and ns["STAGE_RESULTS"] == {}
    assert calls == ["learning.png", "policy-1.png", "policy-3.png"]


def test_training_cells_keep_progress_and_explain_the_selected_policy(notebook, monkeypatch, capsys):
    ns, _ = notebook

    def train(root, output, args, *, on_progress):
        output.mkdir(parents=True)
        assert callable(on_progress)
        for steps in (0, 1, 256, 512):
            on_progress(
                dict(
                    state="training" if steps < 512 else "complete",
                    steps=steps,
                    target=512,
                    unit="timesteps",
                    reward_mean=0.25,
                    steps_per_second=150.0,
                )
            )
        (output / "progress.json").write_text(
            json.dumps({"selected": {"checkpoint": "best.zip"}, "total_decisions": 512})
        )

    monkeypatch.setattr(marine_training, "run_swimming", train)
    _select(ns, RUN_KIND="screen", SPECIES=SPECIES[0], TOTAL_TIMESTEPS="512", USE_GOOGLE_DRIVE=False)
    _run(ns, OPEN)
    assert ns["RECIPES"]["hold"]["rollout_steps"] == 5120
    assert [event["steps"] for event in ns["PROGRESS"]] == [0, 1, 256, 512]
    assert {event["stage"] for event in ns["PROGRESS"]} == {"hold"}
    assert ns["LAST_UPDATE"]["hold"]["state"] == "complete"
    assert ns["STAGE_RESULTS"]["hold"]["decision"] == "train"
    assert ns["STAGE_RESULTS"]["hold"]["checkpoint"] == "best.zip"
    metrics = ns["STAGE_METRICS"]["hold"]
    assert metrics["total_timesteps"] == metrics["total_decisions"] == 512
    out = capsys.readouterr().out
    assert "total_timesteps" in out
    assert "256 / 512 timesteps" in out and " 1 / 512 timesteps" not in out


def test_existing_directories_are_only_candidates_and_evaluation_is_configurable(notebook, monkeypatch, capsys):
    from notebook_support.sb3.curriculum import Curriculum

    ns, calls = notebook
    current = ns["repo_root"] / "experiment"
    earlier = ns["repo_root"] / "source"
    # A fresh run can reuse a prerequisite from an older run in the same session.
    stages = current / "stages"
    for name in ("01_hold", "02_locomote"):
        (stages / name / "checkpoints").mkdir(parents=True)
        (earlier / name / "models").mkdir(parents=True)
    (current / "provenance.json").write_text('{"artifact_layout":"stages/v1"}')
    (stages / "01_hold" / "checkpoints" / "current.zip").touch()
    (stages / "01_hold" / "evaluation").mkdir()
    (stages / "01_hold" / "evaluation" / "gate_verdict.json").touch()
    (earlier / "01_hold" / "models" / "earlier.zip").touch()

    def resolve(driver):
        _resolved(driver, ("hold", "locomote"))
        for node in driver.chain:
            node.reference = node.id
        driver.stage_configs = {node.id: driver.stage_configs[i] for i, node in enumerate(driver.chain)}
        driver.trunk_dir = earlier

    def run_chain(driver, chain):
        _trained(driver, chain)
        if chain[0].id == "hold":
            driver.node_handoff["hold"].update(decision="reuse", reused=True, run_id="source")
        else:
            driver.node_handoff["locomote"].update(decision="judge")

    def evaluate(driver, episodes):
        calls.append(episodes)
        return {"source": "live", "metrics": {"mean_total_reward": 2.5}, "n_episodes": episodes, "checkpoint": "x.zip"}

    monkeypatch.setattr(Curriculum, "open_run", lambda driver: setattr(driver, "run_dir", current))
    monkeypatch.setattr(Curriculum, "resolve", resolve)
    monkeypatch.setattr(Curriculum, "train_chain", run_chain)
    monkeypatch.setattr(Curriculum, "evaluate_target", evaluate)
    for method in ("preflight", "baseline", "prepare_trainer", "prepare_plots", "plots", "replays", "verify_bundle"):
        monkeypatch.setattr(Curriculum, method, lambda driver: ())
    _select(ns, BEHAVIOR="locomote", USE_GOOGLE_DRIVE=False, AUTO_DISCONNECT=False)
    _run(ns, OPEN, REPORT, EVAL_EPISODES=4)
    assert ns["CHECKPOINT_SOURCES"] == {
        "hold": {"current": stages / "01_hold", "prerequisite": earlier / "01_hold"},
        "locomote": {"current": stages / "02_locomote"},
    }
    output = capsys.readouterr().out
    assert "current.zip" in output and "earlier.zip" in output
    assert "verdict recorded: True" in output
    assert ns["STAGE_RESULTS"]["hold"]["source_run"] == "source"
    assert ns["STAGE_RESULTS"]["locomote"]["decision"] == "judge"
    assert calls == [4] and ns["EVALUATION"]["metrics"]["mean_total_reward"] == 2.5
    assert not ns["PROGRESS"]
