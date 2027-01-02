"""Build a campaign without importing the Colab client or opening any runtime."""

import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from environments.shared import swimmer_config
from environments.shared.run_tree import RUN_KINDS
from environments.shared.species_names import require_model_id, species_ids
from environments.shared.stage_manifest import load_stage_manifest
from examples.shared import aerial_config
from notebook_support.sb3 import marine_training
from notebook_support.sb3.session import TrainingConfig

from .notebook import build_script

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = "notebooks/sb3_training.ipynb"
AERIAL_NOTEBOOK = "notebooks/aerial_training.ipynb"


def source(revision: str | None = None, *, path: str = NOTEBOOK) -> tuple[str, str]:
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
        notebook = git("show", f"{revision}:{path}")
    except subprocess.CalledProcessError:
        raise ValueError(f"Fetch the original training commit {revision} and its {path} before continuing") from None
    if launching and notebook != (ROOT / path).read_text():
        raise ValueError(f"Commit or revert local edits to {path} before launching")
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
            if settings["SPECIES"] in aerial_config.SPECIES:
                raise ValueError("Aerial runs do not save periodic checkpoints. Launch a fresh campaign.")
            if settings["ALGORITHM"] != "ppo":
                raise ValueError("The SB3 notebook supports PPO continuation only")
            species = settings["SPECIES"]
            behavior = settings["BEHAVIOR"]
            if species in swimmer_config.SPECIES:
                if stage or not re.fullmatch(rf"checkpoints/{re.escape(behavior)}-[1-9][0-9]*\.zip", checkpoint):
                    raise ValueError("Supply the swimmer's latest relative --checkpoint and omit --stage")
                settings["CHECKPOINT_PATH"] = checkpoint
            else:
                manifest = load_stage_manifest(require_model_id(species, settings["EMBODIMENT"]))
                if checkpoint or (stage and stage not in {node.id for node in manifest.chain_for(behavior)}):
                    raise ValueError("Use a --stage in the original chain and omit --checkpoint for a land run")
                settings["STAGE_OVERRIDE"] = stage or behavior
                budget = 50000 if settings["RUN_KIND"] == "quick_test" else settings.get("TOTAL_TIMESTEPS")
                if checkpoint_step is not None and budget and checkpoint_step >= int(budget):
                    raise ValueError("The checkpoint must leave a positive training budget")
            settings["MODE"] = "resume"
        return build_script(notebook, self.revision, settings, self.run_id, attempt, checkpoint_step=checkpoint_step)


@dataclass(frozen=True)
class _Selection:
    species: list[str]
    seeds: list[int]
    campaign: str = "sb3"
    behavior: str = "hold"

    def validate(self) -> None:
        if not isinstance(self.species, list) or not self.species or not all(isinstance(s, str) for s in self.species):
            raise ValueError("Specify a nonempty species list")
        if not isinstance(self.seeds, list) or not self.seeds or any(type(s) is not int or s < 0 for s in self.seeds):
            raise ValueError("Specify nonnegative integer seeds")
        if len(set(self.seeds)) != len(self.seeds) or len(set(self.species)) != len(self.species):
            raise ValueError("Repeated species or seeds would duplicate a run")
        identifier(self.campaign)
        identifier(self.behavior)


@dataclass(frozen=True)
class AerialCampaign(_Selection):
    """Independent pilots. Only a named, completed parent can initialize a child."""

    algorithm: str = "ppo"
    total_timesteps: int = aerial_config.ROLLOUT
    trunk_from: str = ""

    def jobs(self, revision: str) -> list[Job]:
        self.validate()
        if any(s not in aerial_config.SPECIES for s in self.species):
            raise ValueError("Launch aerial species separately from land and marine campaigns")
        if self.algorithm != "ppo" or self.behavior not in aerial_config.BEHAVIORS:
            raise ValueError(f"Use PPO and one of these aerial behaviors: {', '.join(aerial_config.BEHAVIORS)}")
        steps = self.total_timesteps
        if type(steps) is not int or steps < 1 or steps % aerial_config.ROLLOUT:
            raise ValueError(f"Aerial total_timesteps must be a positive multiple of {aerial_config.ROLLOUT}")
        if any(seed >= 2**32 for seed in self.seeds):
            raise ValueError("Use seeds below 2**32 for aerial PPO")
        if self.trunk_from != "":
            identifier(self.trunk_from)
            if self.trunk_from == "auto" or self.behavior == aerial_config.BEHAVIORS[0]:
                raise ValueError("Only aerial child tasks accept an explicit parent run ID")
        return [
            Job(
                identifier(f"{self.campaign}-{species}-{self.behavior}-s{seed}"),
                revision,
                dict(SPECIES=species, SEED=seed, BEHAVIOR=self.behavior, STEPS=steps, PARENT_DIR=self.trunk_from),
            )
            for species in self.species
            for seed in self.seeds
        ]


@dataclass(frozen=True)
class Campaign(_Selection):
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
        self.validate()
        if self.run_kind not in RUN_KINDS or self.algorithm not in ("ppo", "sac"):
            raise ValueError("Unknown run kind or algorithm")
        identifier(self.embodiment)
        if self.trunk_from:
            identifier(self.trunk_from)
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

        species = (*species_ids(), *swimmer_config.SPECIES) if self.species == ["all"] else self.species
        return [self._job(revision, name, seed) for name in species for seed in self.seeds]

    def _job(self, revision, species, seed):
        form = {k: v for k, v in asdict(self).items() if k not in ("campaign", "species", "seeds") and v is not None}
        form.update(species=species, seed=seed)
        config = TrainingConfig(**form)
        config.check_intervals()
        if species in swimmer_config.SPECIES:
            marine_training.validate(config)
        else:
            manifest = load_stage_manifest(require_model_id(species, self.embodiment))
            target = manifest.resolve_behavior(self.behavior)
            form["behavior"] = target.id
            if not target.warm_start_from:
                if self.trunk_from not in ("auto", ""):
                    raise ValueError("Root stages do not take a parent run")
                form["trunk_from"] = ""
            elif self.run_kind == "certify" and not self.trunk_from:
                raise ValueError("Certification needs a parent run ID or auto")

        name = identifier(f"{self.campaign}-{species}-{self.embodiment}-{form['behavior']}-s{seed}")
        # Notebook interval controls are text so an empty field can request the recipe default.
        for key in ("total_timesteps", "checkpoint_every", "eval_freq"):
            if key in form:
                form[key] = str(form[key])
        return Job(name, revision, {key.upper(): value for key, value in form.items()})
