"""Push archived Hold policies and a zero-torque body with the same shoves, and count recoveries.

A diagnostic that borrows the Recover push judge. It never certifies Recover.
Parameters are ``scale`` (command multiplier after clipping, default 1),
``reset_start`` (first of the consecutive reset seeds, default 9042) and
``levels`` (push strength relative to the capture-velocity push).
"""

import multiprocessing
from statistics import median

import torch

from deploy.batch.tasks import main
from deploy.batch.tasks.archived_hold import HoldProtocol, number, require, reset_seed
from environments.shared.config import load_stage_config
from environments.shared.file_io import atomic_write_json
from environments.shared.recovery_evaluation import roll_recovery_panel, zero_action_controller
from environments.shared.reporting.stance_report import model_env_class

DOMAINS = ("nominal", "randomized")
FRICTION = (0.6, 1.2)
BODY_SCALE = (0.9, 1.1)
ZERO = "zero"

hold = None
recovery: dict = {}
policies: list = []


def recovery_protocol():
    """Read the push recipe and its judge from the species' own Recover stage."""
    stage = load_stage_config(hold.model, "recover")
    env = dict(stage["env_kwargs"])
    gate = stage["curriculum_kwargs"]
    require(env.pop("perturbation_capture_velocity_multiple", None) == 1.0, "Recover has no reference push")
    return {
        "env": env,
        "t_recover_steps": gate["recovery_t_recover_steps"],
        "dwell_steps": gate["recovery_dwell_steps"],
        "episodes": gate["min_eval_episodes"],
    }


def physics_draw(env, domain):
    """Read back the physics that this episode really used."""
    factors = env.episode_physics_factors
    if domain == "nominal":
        require(factors is None, "Unexpected nominal randomization")
        return None
    friction, masses = factors["friction"], tuple(factors["body_mass_scale"])
    require(
        FRICTION[0] <= friction <= FRICTION[1]
        and (env.model.geom_friction[env._pad_ids, 0] == friction).all()
        and BODY_SCALE[0] <= min(masses) < max(masses) <= BODY_SCALE[1],
        "Invalid physics draw",
    )
    return friction, masses


def _controls(index):
    hold.verify_controls(policies[index])


@torch.inference_mode()
def match(args):
    """Give every controller the same reset, physics and pushes."""
    domain, level, seed, scale = args
    outcomes, reference = {}, None
    env_class = model_env_class(hold.model)
    with env_class(**recovery["env"], perturbation_capture_velocity_multiple=level) as env:
        if domain == "randomized":
            env._configure_episode_physics(randomize_friction=FRICTION, randomize_body_mass_scale=BODY_SCALE)
        controllers = {ZERO: zero_action_controller(env.action_space.shape[0])}
        for index, (actor, _) in enumerate(policies):
            controllers[index] = lambda obs, actor=actor: scale * actor(obs)
        for key, predict in controllers.items():
            panel = roll_recovery_panel(
                env,
                predict,
                controller_id=str(key),
                episodes=1,
                seed=seed,
                t_recover_steps=recovery["t_recover_steps"],
                dwell_steps=recovery["dwell_steps"],
            )
            drawn = (panel.schedules[seed], physics_draw(env, domain))
            if key == ZERO:
                reference = drawn
                require(drawn[0] and not env.data.actuator_force.any(), "Invalid zero-torque run")
            require(drawn == reference, "Controllers saw different pushes or physics")
            (episode,) = panel.episodes
            outcomes[key] = {
                "success": bool(episode.success),
                "full_horizon": bool(episode.full_horizon),
                "pushes": episode.n_pushes,
                "recovered": episode.n_recovered,
                "delays_ms": [
                    round(1000 * hold.dt * (s.recovery_step - s.end_step)) for s in panel.shoves if s.recovered
                ],
            }
    return outcomes


def compare(policy, zero):
    """Pair the policy with the passive body on every reset."""
    delays = [ms for row in policy for ms in row["delays_ms"]]
    pairs = [p["success"] - z["success"] for p, z in zip(policy, zero, strict=True)]
    metrics = {
        "success": sum(row["success"] for row in policy),
        "zero_success": sum(row["success"] for row in zero),
        "wins": pairs.count(1),
        "losses": pairs.count(-1),
        "pushes": sum(row["pushes"] for row in policy),
        "recovered": sum(row["recovered"] for row in policy),
    }
    if delays:
        metrics["median_ms"] = int(median(delays))
    return metrics


def run(request):
    global hold, recovery
    torch.set_num_threads(1)
    settings = request.settings(scale=1.0, reset_start=9042, levels=[0.5, 0.75, 1.0])
    scale = number(settings["scale"], 0, 1, "scale")
    start = reset_seed(settings["reset_start"])
    levels = settings["levels"]
    require(isinstance(levels, list) and 1 <= len(levels) <= 4, "levels must list one to four push strengths")
    levels = [number(level, 0, 2, "Push level") for level in levels]
    require(len(set(levels)) == len(levels), "Push levels must differ")
    hold = HoldProtocol(request.species)
    recovery = recovery_protocol()
    print(f"Verified {hold.model} Hold task {hold.task['task_sha256']}", flush=True)
    if request.check:
        policies.clear()
        for domain in DOMAINS:
            match((domain, levels[0], start, scale))
        return
    require(request.runs, "Choose at least one published Hold run")
    policies[:] = [hold.load(source.path) for source in request.runs]
    metrics: list[dict] = [{} for _ in policies]
    evidence = []
    with multiprocessing.get_context("fork").Pool() as pool:
        pool.map(_controls, range(len(policies)), chunksize=1)
        for domain in DOMAINS:
            for level in levels:
                jobs = [(domain, level, seed, scale) for seed in range(start, start + recovery["episodes"])]
                matches = pool.map(match, jobs, chunksize=1)
                zero = [outcome[ZERO] for outcome in matches]
                label = f"{domain}_{round(100 * level)}"
                evidence.append({"condition": label, "controller": ZERO, "resets": zero})
                for index, source in enumerate(request.runs):
                    rows = [outcome[index] for outcome in matches]
                    evidence.append({"condition": label, "controller": source.run_id, "resets": rows})
                    metrics[index].update({f"{label}_{k}": v for k, v in compare(rows, zero).items()})
                print(f"Finished {label}", flush=True)
    # A comparison, so there is no verdict to pass or fail.
    request.write([(None, row) for row in metrics])
    atomic_write_json(request.output / "resets.json", evidence, indent=None)


if __name__ == "__main__":
    main(run, __doc__)
