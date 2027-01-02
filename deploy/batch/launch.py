"""Plan or submit anatomical PPO behaviors. Deployment values come from the operator's shell."""

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
from dataclasses import dataclass

from environments.shared.constants import PUBLICATION_PANEL_EPISODES
from environments.shared.seed_plan import paired_panel_seeds, validate_panel_seeds
from environments.shared.species_names import require_model_id
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3 import marine_training
from notebook_support.sb3.cli import add_behavior_argument, add_interval_arguments, add_swimmer_arguments
from notebook_support.sb3.session import TrainingConfig

from . import aerial, campaign
from .recipe import SWIMMER_OPTIONS, batch_species, normalize, pack_runs, screen_config, staged_config, validate_bucket
from .timing import inherited_hours, resources


@dataclass(frozen=True)
class Deployment:
    project: str
    region: str
    digest: str
    version: str | None = None
    bucket: str | None = None

    def __post_init__(self):
        if not re.fullmatch("[a-z][a-z0-9-]{4,28}[a-z0-9]", self.project):
            raise ValueError("Set PROJECT_ID to a project ID")
        if not re.fullmatch("[a-z]+-[a-z]+[0-9]+", self.region):
            raise ValueError("Set REGION to a Compute Engine region")
        if not re.fullmatch("sha256:[0-9a-f]{64}", self.digest):
            raise ValueError("Set IMAGE_DIGEST to the published image digest")
        if (self.bucket is None) == (self.version is None):
            raise ValueError("Set exactly one of GCS_BUCKET or SECRET_VERSION")
        if self.bucket is not None:
            validate_bucket(self.bucket)
        elif not re.fullmatch("[1-9][0-9]*", self.version or ""):
            raise ValueError("Set SECRET_VERSION to the authorized version number")

    @property
    def image(self):
        return f"{self.region}-docker.pkg.dev/{self.project}/meso-train/trainer@{self.digest}"

    @property
    def secret(self):
        return f"projects/{self.project}/secrets/meso-drive/versions/{self.version}"

    @property
    def environment(self):
        if self.bucket:
            return {"variables": {"GCS_BUCKET": self.bucket}}
        return {"secretVariables": {"MESO_DRIVE": self.secret}}

    @property
    def service_account(self):
        name = "meso-gcs-batch" if self.bucket else "meso-batch"
        account: dict[str, object] = {"email": f"{name}@{self.project}.iam.gserviceaccount.com"}
        if self.bucket:
            account["scopes"] = ["https://www.googleapis.com/auth/cloud-platform"]
        return account

    def gcloud(self, action, job_id, *args, data=None):
        return subprocess.check_output(
            [
                "gcloud",
                "batch",
                "jobs",
                action,
                job_id,
                "--location",
                self.region,
                "--project",
                self.project,
                "--format=json",
                *args,
            ],
            text=True,
            input=data,
        )


def job(
    deploy,
    species,
    seed,
    kind,
    run_id,
    *,
    behavior=None,
    trunk_from=None,
    resume=False,
    final_only=False,
    swimmer_options=None,
    checkpoint_every=None,
    eval_freq=None,
    timeout_hours=None,
):
    """Build one job. A sequence of seeds trains side by side on the same VM."""
    packed = not isinstance(seed, int)
    seeds = list(seed) if packed else [seed]
    swimmer = species in marine_training.SPECIES
    if swimmer and kind != "screen":
        raise ValueError("Swimmers use screens. For a quick test pass --total-timesteps 5120.")
    if not swimmer and (swimmer_options is not None or kind not in {"quick_test", "certify"}):
        raise ValueError("Screen options apply only to swimmers")
    if species not in batch_species() or any(not 0 <= value < 2**32 - 1000 for value in seeds):
        raise ValueError("Invalid species, seed or run kind")
    if packed:
        pack_runs(run_id, seeds)
        if swimmer:
            raise ValueError("Swimmer screens have no pass or fail. Submit their seeds separately.")
        if not deploy.bucket:
            raise ValueError("--seeds requires Cloud Storage")
    behavior, trunk_from = normalize(species, behavior, trunk_from, kind=kind)
    command = [
        "-m",
        "deploy.batch.pack" if packed else "deploy.batch.worker",
        "--species",
        species,
        "--seeds" if packed else "--seed",
        *map(str, seeds),
        "--kind",
        kind,
        "--run-id",
        run_id,
        "--image",
        deploy.digest,
    ]
    # Keep the original command for Hold so a replacement can use its pinned image.
    budget = 0
    if swimmer:
        options = dict(swimmer_options or {})
        for key, value in (("checkpoint_every", checkpoint_every), ("eval_freq", eval_freq)):
            if value is not None:
                if key in options:
                    raise ValueError(f"Duplicate setting for {key}")
                options[key] = value
        config = screen_config(species, seed, behavior, options)
        command.extend(["--behavior", behavior, "--swimmer-options", json.dumps(options, sort_keys=True)])
        budget = marine_training.timestep_budget(config)
    else:
        config = staged_config(species, kind, checkpoint_every, eval_freq)
        # Every certifying land chain includes Hold. Workers additionally check any larger command panels.
        if not config.quick_test:
            panels = paired_panel_seeds(PUBLICATION_PANEL_EPISODES)
            for value in seeds:
                validate_panel_seeds(value, config.n_envs, *panels, recovery=behavior == "recover")
        if behavior != TrainingConfig.behavior:
            command.extend(["--behavior", behavior, "--trunk-from", trunk_from])
        if checkpoint_every is not None and str(checkpoint_every).strip():
            command.extend(["--checkpoint-every", str(config.checkpoint_interval)])
        if config.eval_freq is not None:
            command.extend(["--eval-freq", str(config.eval_freq)])
    if final_only:
        if not deploy.bucket or resume:
            raise ValueError("--final-only requires a new Cloud Storage job")
        command.append("--final-only")
    if resume:
        command.append("--resume")
    limits = resources(kind, packed, budget, timeout_hours)
    return task_spec(deploy, command, species, behavior, kind, run_id, seeds, limits)


def task_spec(deploy, command, species, behavior, kind, run_id, seeds, limits):
    """One container with the same credentials, resource limits and labels for each training route."""
    policy = {"machineType": "e2-standard-4", "provisioningModel": "STANDARD"}
    if limits.large_disk:
        policy["bootDisk"] = {"type": "pd-balanced", "sizeGb": "100"}
    task = {
        "runnables": [
            {
                "environment": {"variables": {"MESO_TIMEOUT_HOURS": str(limits.hours)}},
                "container": {"imageUri": deploy.image, "entrypoint": "python", "commands": command},
            }
        ],
        "environment": deploy.environment,
        "computeResource": {"cpuMilli": "4000", "memoryMib": "14000"},
        "maxRetryCount": 0,
        "maxRunDuration": f"{limits.hours * 3600}s",
    }
    return {
        "taskGroups": [{"taskCount": "1", "parallelism": "1", "taskSpec": task}],
        "allocationPolicy": {
            "instances": [{"blockProjectSshKeys": True, "policy": policy}],
            "serviceAccount": deploy.service_account,
        },
        "labels": {
            "species": species,
            "behavior": behavior,
            "seed": "-".join(map(str, seeds)),
            "kind": kind,
            "run": run_id,
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def _seed(labels):
    """Read back the single seed or the packed group from a job's label."""
    seeds = [int(value) for value in labels["seed"].split("-")]
    return seeds if len(seeds) > 1 else seeds[0]


def _commands(spec):
    return spec["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"]


def _swimmer_options(spec):
    value = _option(spec, "--swimmer-options")
    return json.loads(value) if value is not None else None


def _option(spec, flag):
    command = _commands(spec)
    return command[command.index(flag) + 1] if flag in command else None


def _existing_job(deploy, previous, *, watch=False, timeout_hours=None):
    # A deterministic next ID lets Batch reject two replacements of the same job.
    if not re.fullmatch(r"meso-[0-9a-f]{20}-[0-9]{1,6}", previous):
        raise ValueError("Use the Batch job ID returned by this launcher")
    run_id, attempt = previous.rsplit("-", 1)
    old = json.loads(deploy.gcloud("describe", previous))
    if not watch and old["status"]["state"] not in {"FAILED", "CANCELLED"}:
        raise ValueError("Resume only a failed or cancelled job")
    labels = old["labels"]
    task = old["taskGroups"][0]["taskSpec"]
    container = task["runnables"][0]["container"]
    if not watch and (labels["kind"] == "aerial" or "--final-only" in container["commands"]):
        raise ValueError("A final-only job has no recovery checkpoints")
    if (
        labels["run"] != run_id
        or container["imageUri"] != deploy.image
        or task["environment"] != deploy.environment
        or old["allocationPolicy"]["serviceAccount"]["email"] != deploy.service_account["email"]
    ):
        raise ValueError("Use the original deployment and bucket or Drive secret version")
    spec = job(
        deploy,
        labels["species"],
        _seed(labels),
        labels["kind"],
        run_id,
        behavior=labels.get("behavior"),
        trunk_from=_option(old, "--trunk-from"),
        swimmer_options=_swimmer_options(old),
        checkpoint_every=_option(old, "--checkpoint-every"),
        eval_freq=_option(old, "--eval-freq"),
        resume=not watch or "--resume" in container["commands"],
        final_only="--final-only" in container["commands"],
        timeout_hours=inherited_hours(task["maxRunDuration"]) if timeout_hours is None else timeout_hours,
    )
    variables = task["runnables"][0].get("environment", {}).get("variables", {})
    if campaign.KEY in variables:
        campaign.install(spec, variables[campaign.KEY])
    expected = _commands(spec)
    allowed = (expected,) if watch else (expected, expected[:-1])
    if container["entrypoint"] != "python" or container["commands"] not in allowed:
        raise ValueError("Previous worker command does not match its recipe")
    return (previous if watch else f"{run_id}-{int(attempt) + 1}"), spec


def replacement(deploy, previous, *, timeout_hours=None):
    return _existing_job(deploy, previous, timeout_hours=timeout_hours)


def progression(deploy, job_id, spec, through, *, watch=False):
    """Preflight every proposed child before submitting any billable job."""
    labels = spec["labels"]
    species, seed = labels["species"], _seed(labels)
    task = spec["taskGroups"][0]["taskSpec"]
    if (
        not deploy.bucket
        or labels["kind"] != "certify"
        or not isinstance(seed, int)
        or campaign.KEY in task["runnables"][0]["environment"]["variables"]
    ):
        raise ValueError("--advance-through requires a single land certification seed in GCS outside a Hold campaign")
    end, _ = normalize(species, through)
    manifest = load_stage_manifest(require_model_id(species, "anatomical"))
    chain = [node.id for node in manifest.chain_for(end)]
    if labels["behavior"] not in (chain if watch else chain[:-1]):
        raise ValueError("--advance-through must name a later behavior in the same chain")

    jobs = [(job_id, spec)]
    parent = labels["run"]
    for behavior in chain[chain.index(labels["behavior"]) + 1 :]:
        # Retries or concurrent watchers derive the same child, even after a replacement attempt.
        run_id = "meso-" + hashlib.sha256(f"{parent}/{behavior}".encode()).hexdigest()[:20]
        child = job(
            deploy,
            species,
            seed,
            "certify",
            run_id,
            behavior=behavior,
            trunk_from=parent,
            final_only="--final-only" in _commands(spec),
            checkpoint_every=_option(spec, "--checkpoint-every"),
            eval_freq=_option(spec, "--eval-freq"),
            timeout_hours=inherited_hours(task["maxRunDuration"]),
        )
        jobs.append((run_id + "-0", child))
        parent = run_id
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("species", choices=(*batch_species(), *aerial.SPECIES), nargs="?")
    add_behavior_argument(parser)
    parser.add_argument("--trunk-from", help="Prerequisite run ID or auto (default for later stages)")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int)
    seeds.add_argument(
        "--seeds", type=int, nargs="+", help="Train two or three land seeds side by side on one VM (Cloud Storage only)"
    )
    parser.add_argument("--campaign", help="Require a matching frozen Hold campaign manifest")
    parser.add_argument("--quick-test", action="store_true", help="Short land curriculum")
    parser.add_argument("--total-timesteps", help="Glide or swimmer budget. For swimmers, zero screens a checkpoint")
    add_interval_arguments(parser)
    parser.add_argument(
        "--checkpoint-path", help="Published swimmer checkpoint relative to <species>/anatomical/ppo_screen/"
    )
    add_swimmer_arguments(parser)
    parser.add_argument(
        "--final-only",
        action="store_true",
        help="Upload only the finished run to GCS. Interrupted runs cannot resume.",
    )
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument("--resume", metavar="JOB_ID")
    prior.add_argument("--watch", metavar="JOB_ID", help="Reattach --advance-through to a submitted job")
    parser.add_argument(
        "--advance-through", metavar="BEHAVIOR", help="Watch GCS certification and submit through this behavior"
    )
    parser.add_argument("--timeout-hours", type=int, help="Override this attempt’s task limit in whole hours")
    parser.add_argument("--saved-steps", type=int, help="Preview a swimmer resume from this verified job-relative step")
    parser.add_argument("--submit", action="store_true", help="Submit to Batch. Otherwise only print the plan.")
    args = parser.parse_args()
    options = {k: v for k, v in vars(args).items() if k in SWIMMER_OPTIONS and v is not None}
    if args.campaign:
        if (
            args.resume
            or args.quick_test
            or args.final_only
            or args.behavior not in (None, "hold")
            or args.trunk_from is not None
            or set(options) - {"checkpoint_every", "eval_freq"}
        ):
            parser.error("--campaign requires a fresh full Hold recipe. Resume inherits its original recipe.")
        for flag in ("checkpoint_every", "eval_freq"):
            if str(options.setdefault(flag, campaign.CADENCE)) != str(campaign.CADENCE):
                parser.error("Campaign saves and evaluations must both use 50,000 steps")
    controls = (args.species, args.seed, args.seeds, args.behavior, args.trunk_from, options or None)
    if args.resume and (args.quick_test or args.final_only or any(value is not None for value in controls)):
        parser.error("Resume uses the settings of the original job")
    if args.saved_steps is not None and (not args.resume or args.submit):
        parser.error("--saved-steps is for a resume preview only")
    if args.watch is not None and (
        not args.watch
        or args.advance_through is None
        or args.timeout_hours is not None
        or args.campaign
        or args.quick_test
        or args.final_only
        or any(value is not None for value in controls)
    ):
        parser.error("Use --watch with --advance-through and the settings of the original job")
    if not args.resume and not args.watch and not args.species:
        parser.error("Select a species or use --resume")
    try:
        deploy = Deployment(
            os.environ["PROJECT_ID"],
            os.getenv("REGION", "us-central1"),
            os.environ["IMAGE_DIGEST"],
            version=os.getenv("SECRET_VERSION"),
            bucket=os.getenv("GCS_BUCKET"),
        )
        if args.watch:
            job_id, spec = _existing_job(deploy, args.watch, watch=True)
        elif args.resume:
            job_id, spec = replacement(deploy, args.resume, timeout_hours=args.timeout_hours)
        elif args.species in aerial.SPECIES:
            if (
                args.seeds
                or args.campaign
                or args.advance_through
                or args.quick_test
                or set(options) - {"total_timesteps"}
            ):
                raise ValueError("Use one aerial behavior, one seed and --total-timesteps. Only final files are saved.")
            run_id = "meso-" + secrets.token_hex(10)
            job_id = run_id + "-0"
            spec = aerial.job(
                deploy,
                args.species,
                args.seed if args.seed is not None else 0,
                run_id,
                behavior=args.behavior or "hold",
                steps=int(options.get("total_timesteps", aerial.QUICK_STEPS)),
                parent=args.trunk_from,
                timeout_hours=args.timeout_hours,
            )
        else:
            run_id = "meso-" + secrets.token_hex(10)
            job_id = run_id + "-0"
            seed = args.seeds or (TrainingConfig.seed if args.seed is None else args.seed)
            checkpoint_every = options.pop("checkpoint_every", None)
            eval_freq = options.pop("eval_freq", None)
            spec = job(
                deploy,
                args.species,
                seed,
                "quick_test" if args.quick_test else "screen" if args.species in marine_training.SPECIES else "certify",
                run_id,
                behavior=args.behavior,
                trunk_from=args.trunk_from,
                final_only=args.final_only,
                timeout_hours=args.timeout_hours,
                swimmer_options=options or None,
                checkpoint_every=checkpoint_every,
                eval_freq=eval_freq,
            )
            if args.campaign:
                campaign.bind(args.campaign, spec, deploy.digest, args.seeds or [seed])
        if args.advance_through is not None:
            jobs = progression(deploy, job_id, spec, args.advance_through, watch=bool(args.watch))
    except (IndexError, KeyError, ValueError, OSError) as exc:
        parser.error(f"Missing or invalid deployment setting or job metadata: {exc}")
    labels = spec["labels"]
    seed = _seed(labels)
    packed = not isinstance(seed, int)
    title = f"seeds {' '.join(map(str, seed))}" if packed else f"seed {seed}"
    print(f"Job {job_id} · {labels['species']} · {labels['behavior']} · {labels['kind']} · {title}")
    if packed:
        print("Side by side on one VM · run IDs " + " ".join(pack_runs(labels["run"], seed).values()))
    task = spec["taskGroups"][0]["taskSpec"]
    hours = inherited_hours(task["maxRunDuration"])
    if args.saved_steps is not None and labels["kind"] != "screen":
        parser.error("--saved-steps applies to swimmer resume previews only")
    if labels["kind"] == "aerial":
        print(f"Aerial run ID: {labels['run']}")
        print(f"Experimental glide · {_option(spec, '--steps')} decisions")
        if parent := _option(spec, "--parent"):
            print(f"Previous aerial run: {parent}")
    elif labels["kind"] == "screen":
        config = screen_config(labels["species"], seed, labels["behavior"], _swimmer_options(spec))
        budget = marine_training.timestep_budget(config)
        amount = f"{budget:,} additional steps"
        if args.resume:
            amount = f"{budget:,} total budget · remaining steps verified at restore"
            if args.saved_steps is not None:
                if not 0 <= args.saved_steps <= budget:
                    parser.error("Saved steps exceed the original budget or are negative")
                amount = f"{budget - args.saved_steps:,} remaining steps at supplied recovery point"
        print(
            f"Swimmer screen · {amount} · "
            f"checkpoint interval {config.checkpoint_interval:,} · evaluation seeds {config.eval_seeds}"
        )
        if "bootDisk" in spec["allocationPolicy"]["instances"][0]["policy"]:
            print("Long swimmer run · 100 GiB boot disk")
    else:
        config = staged_config(
            labels["species"], labels["kind"], _option(spec, "--checkpoint-every"), _option(spec, "--eval-freq")
        )
        evaluation = f"{config.eval_freq:,}" if config.eval_freq else "stage default"
        print(f"Checkpoint interval {config.checkpoint_interval:,} · evaluation interval {evaluation}")
    backend = "Cloud Storage" if deploy.bucket else "Google Drive"
    uploads = (
        "final files only (no resume)"
        if labels["kind"] == "aerial" or "--final-only" in _commands(spec)
        else "recovery checkpoints and final files"
    )
    print(f"{backend} · {uploads}")
    if (trunk := _option(spec, "--trunk-from")) is not None:
        print(f"Prerequisite run: {trunk or 'reuse disabled'}")
    if args.advance_through is not None:
        chain = " → ".join(item["labels"]["behavior"] for _, item in jobs)
        print(f"Watch {chain} · up to {len(jobs) - bool(args.watch)} new jobs · {hours}-hour limit each", flush=True)
        if args.submit:
            from .advance import run

            try:
                run(deploy, jobs, watch=bool(args.watch))
            except (ValueError, OSError, IndexError, KeyError, subprocess.CalledProcessError) as exc:
                parser.exit(1, f"Progression stopped: {exc}\n")
        else:
            print("Preview only. Add --submit and keep the operator process running.")
    elif args.submit:
        deploy.gcloud("submit", job_id, "--config=-", data=json.dumps(spec))
        print("Submitted. Check the job status in Batch.")
    else:
        print(f"Preview only. One e2-standard-4, {hours}-hour limit, automatic retries off. Add --submit to launch.")


if __name__ == "__main__":
    main()
