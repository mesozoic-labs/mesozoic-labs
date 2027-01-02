"""Train one aerial task or a chain of adjacent tasks in the current Actions job."""

import os
from pathlib import Path

from environments.shared.motion.aerial import Task
from environments.shared.motion.aerial_config import BEHAVIORS
from environments.shared.motion.train_aerial import train


def main() -> None:
    target = Task(os.environ["SPECIES"], os.environ["BEHAVIOR"])
    steps, seed = int(os.environ["STEPS"]), int(os.environ["SEED"])
    curriculum = os.environ["CURRICULUM"].lower()
    if curriculum not in ("true", "false"):
        raise ValueError("curriculum must be true or false")
    stages = BEHAVIORS[: BEHAVIORS.index(target.behavior) + 1] if curriculum == "true" else (target.behavior,)
    root = Path(os.environ["RUNNER_TEMP"]) / "aerial"
    root.mkdir()
    lines = [
        f"## Experimental aerial PPO · `{target.species}`",
        "",
        f"Source commit `{os.environ['GITHUB_SHA']}` · seed {seed} · {steps:,} decisions per behavior",
        "",
        "| Behavior | Controller | Completed | Settled | Mean return | Mean absolute speed error (m/s) | Mean absolute course error (°) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    # Accept only checkpoints produced in this job. Both SB3 and its normalizer can load executable objects.
    previous = None
    for behavior in stages:
        print(f"Training {behavior} for {steps:,} decisions", flush=True)
        directory = root / behavior
        report = train(Task(target.species, behavior), directory, steps=steps, seed=seed, warm_start=previous)
        previous = directory
        for key, label in (("policy", "PPO"), ("scripted", "Scripted")):
            result = report[key]["summary"]
            lines.append(
                f"| {behavior} | {label} | {result['completed']}/{result['trials']} "
                f"| {result['settled']}/{result['trials']} | {result['mean_return']:.3f} "
                f"| {result['mean_speed_error_m_s']:.3f} | {result['mean_course_error_deg']:.3f} |"
            )
    lines += [
        "",
        "Compare controllers within each behavior. A completed glide can still miss its targets.",
        "",
        "To replay a trusted run, extract this artifact into `aerial/` at the source commit above "
        "and run the following command with the training dependencies installed.",
        "",
        f"`python -m environments.shared.motion.train_aerial --evaluate aerial/{target.behavior}`",
        "",
    ]
    summary = "\n".join(lines)
    (root / "summary.md").write_text(summary, encoding="utf-8")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as output:
        output.write(summary)


if __name__ == "__main__":
    main()
