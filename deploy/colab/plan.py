"""Build a campaign without importing the Colab client or opening any runtime."""

import io
import re
import subprocess
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

from environments.shared import swimmer_config
from environments.shared.motion import ppo
from environments.shared.run_tree import RUN_KINDS, SCREEN
from environments.shared.species_names import model_ids, require_model_id
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3.session import TrainingConfig, TrainingSession

from .notebook import build_script

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = "notebooks/sb3_training.ipynb"


def source(revision: str | None = None) -> tuple[str, str]:
    """Use the exact committed notebook that the remote setup cell will check out."""

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT, text=True)

    launching = revision is None
    if launching:
        revision = git("rev-parse", "HEAD").strip()
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a complete Git commit ID")
    try:
        if git("rev-parse", "--verify", f"{revision}^{{commit}}").strip() != revision:
            raise ValueError("Training revision must be a commit")
        notebook = git("show", f"{revision}:{NOTEBOOK}")
    except subprocess.CalledProcessError:
        raise ValueError(
            f"Fetch the original training commit {revision} and its SB3 notebook before continuing"
        ) from None
    if launching and notebook != (ROOT / NOTEBOOK).read_text():
        raise ValueError("Commit or revert local SB3 notebook edits before launching")
    return revision, notebook


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,200}", value):
        raise ValueError("Use a plain name with letters, digits, underscores or hyphens")
    return value


@dataclass(frozen=True)
class Job:
    run_id: str
    revision: str
    settings: dict

    def script(
        self,
        notebook: str,
        attempt: int = 1,
        *,
        stage: str = "",
        checkpoint: str = "",
        checkpoint_step: int | None = None,
    ) -> str:
        settings = self.settings.copy()
        if attempt > 1:
            if settings["ALGORITHM"] != "ppo":
                raise ValueError("The SB3 notebook supports PPO continuation only")
            species = settings["SPECIES"]
            behavior = settings["BEHAVIOR"]
            if species in swimmer_config.SPECIES:
                if settings["RUN_KIND"] != SCREEN:
                    raise ValueError("Resume requires an independent swimmer screen. Start a fresh certification run.")
                if stage or not re.fullmatch(rf"checkpoints/{re.escape(behavior)}-[1-9][0-9]*\.zip", checkpoint):
                    raise ValueError("Supply the swimmer's latest relative --checkpoint and omit --stage")
                settings["CHECKPOINT_PATH"] = checkpoint
            else:
                model = require_model_id(species, settings["EMBODIMENT"])
                if ppo.recipe_for(model):
                    raise ValueError("This task saves only the final policy. Start a new campaign to train again.")
                manifest = load_stage_manifest(model)
                if checkpoint or (stage and stage not in {node.id for node in manifest.chain_for(behavior)}):
                    raise ValueError("Use a --stage in the original chain and omit --checkpoint for a land run")
                settings["STAGE_OVERRIDE"] = stage or behavior
                budget = 50000 if settings["RUN_KIND"] == "quick_test" else settings.get("TOTAL_TIMESTEPS")
                if checkpoint_step is not None and budget and checkpoint_step >= int(budget):
                    raise ValueError("The checkpoint must leave a positive training budget")
            settings["MODE"] = "resume"
        return build_script(notebook, self.revision, settings, self.run_id, attempt, checkpoint_step=checkpoint_step)


def _supports(model, behavior):
    # Named aerial pilots are opt-in. Existing bulk campaigns keep their original scope.
    if recipe := ppo.recipe_for(model):
        return behavior == recipe.behavior
    if model.species in swimmer_config.SPECIES:
        return behavior in swimmer_config.BEHAVIORS
    return any(behavior in (stage.id, stage.recipe) for stage in load_stage_manifest(model).deliverables)


@dataclass(frozen=True)
class Campaign:
    species: list[str]
    seeds: list[int]
    campaign: str = "sb3"
    behavior: str | None = None
    embodiment: str = "anatomical"
    algorithm: str = "ppo"
    run_kind: str = "certify"
    trunk_from: str = "auto"
    n_envs: int = 4
    total_timesteps: int | None = None
    checkpoint_every: int | None = None
    eval_freq: int | None = None
    replay_dashboard: bool | None = None

    def jobs(self, revision: str) -> list[Job]:
        if not isinstance(self.species, list) or not self.species or not all(isinstance(s, str) for s in self.species):
            raise ValueError("Specify a nonempty species list")
        if not isinstance(self.seeds, list) or not self.seeds or any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("Specify nonnegative integer seeds")
        if len(set(self.seeds)) != len(self.seeds) or len(set(self.species)) != len(self.species):
            raise ValueError("Repeated species or seeds would duplicate a run")
        if self.run_kind not in RUN_KINDS or self.algorithm not in ("ppo", "sac"):
            raise ValueError("Unknown run kind or algorithm")
        for value in (self.campaign, self.embodiment):
            identifier(value)
        if self.behavior is not None:
            identifier(self.behavior)
        if type(self.n_envs) is not int or self.n_envs < 1:
            raise ValueError("n_envs must be a positive integer")
        if self.total_timesteps is not None and (
            type(self.total_timesteps) is not int or self.total_timesteps < 1 or self.run_kind == "quick_test"
        ):
            raise ValueError("Specify a positive timestep budget or omit it for quick_test")
        if self.replay_dashboard is not None and type(self.replay_dashboard) is not bool:
            raise ValueError("replay_dashboard must be a boolean")
        for interval in (self.checkpoint_every, self.eval_freq):
            if interval is not None and type(interval) is not int:
                raise ValueError("Use integer save and evaluation intervals")

        species = self.species
        if species == ["all"]:
            # Keep the default Hold campaign scoped to models that actually train Hold.
            behavior = self.behavior or "hold"
            species = [m.species for m in model_ids() if m.embodiment == self.embodiment and _supports(m, behavior)]
            if not species:
                raise ValueError(f"No {self.embodiment} models support {behavior!r}")
        return [self._job(revision, name, seed) for name in species for seed in self.seeds]

    def _run_id(self, species, behavior, seed):
        return identifier(f"{self.campaign}-{species}-{self.embodiment}-{behavior}-s{seed}")

    def _job(self, revision, species, seed):
        form = {k: v for k, v in asdict(self).items() if k not in ("campaign", "species", "seeds") and v is not None}
        model = require_model_id(species, self.embodiment)
        recipe = ppo.recipe_for(model, self.behavior)
        form.update(species=species, seed=seed, behavior=self.behavior or (recipe.behavior if recipe else "hold"))
        run_id = ""
        if recipe and recipe.aerial:
            run_id = self._run_id(species, form["behavior"], seed)
            form.setdefault("total_timesteps", recipe.timesteps)
            if self.trunk_from == "auto":
                form["trunk_from"] = ""
        elif species in swimmer_config.SPECIES and self.run_kind == "certify":
            run_id = self._run_id(species, form["behavior"], seed)
        config = TrainingConfig(**form, run_id=run_id)
        config.check_intervals()
        if recipe or species in swimmer_config.SPECIES:
            with redirect_stdout(io.StringIO()):
                session = TrainingSession(ROOT, display_inline=False)
                session.configure(config)
            assert session.config is not None
            form["run_kind"] = session.config.run_kind
        else:
            if self.trunk_from:
                identifier(self.trunk_from)
            manifest = load_stage_manifest(model)
            target = manifest.resolve_behavior(form["behavior"])
            form["behavior"] = target.id
            if not target.warm_start_from:
                if self.trunk_from not in ("auto", ""):
                    raise ValueError("Root stages do not take a parent run")
                form["trunk_from"] = ""
            elif self.run_kind == "certify" and not self.trunk_from:
                raise ValueError("Certification needs a parent run ID or auto")

        name = run_id or self._run_id(species, form["behavior"], seed)
        # Notebook interval controls are text so an empty field can request the recipe default.
        for key in ("total_timesteps", "checkpoint_every", "eval_freq"):
            if key in form:
                form[key] = str(form[key])
        return Job(name, revision, {key.upper(): value for key, value in form.items()})
