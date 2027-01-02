# Train and inspect a behavior

All 13 [models](SPECIES_CATALOG.md) support PPO in
[Colab](#train-in-colab), [GitHub Actions](#train-with-github-actions) and
[the terminal](#run-the-same-session-from-a-terminal). Each species has an
`anatomical` model. The `robot` embodiment is available for
`compsognathus_longipes` and `triceratops_horridus`.

| Model | Behavior for a first run | Default steps | Short check |
| --- | --- | ---: | --- |
| Nine models in the land curriculum | `hold` | 11,000,000 | 65,536 steps |
| [Stegosaurus](../environments/stegosaurus_stenops/README.md) | `locomote` | 3,360 | 168 steps |
| [Nanaimoteuthis and Keuppia](../environments/shared/motion/SWIMMING.md) | `hold` | 11,000,000 | 5,120 steps |
| [Quetzalcoatlus](../environments/quetzalcoatlus_northropi/README.md) | `glide` | 32,000 | 800 steps |

For Stegosaurus and Quetzalcoatlus, choose `preflight` or `train`. Use a positive
multiple of 168 steps for the walk or 800 steps for the glide. Both use PPO screens.

The [swimmers](../environments/shared/motion/SWIMMING.md#certify-a-swimmer) train one PPO stage
per run in order, `hold` → `recover` → `locomote` → `follow_direction`. Each stage after Hold
needs a verified pass from the previous stage. Choose `screen` to try any task independently.

For Quetzalcoatlus, `glide` keeps the original pilot. Choose `hold`, `recover`, `locomote` or
`follow_direction` for a [commanded glide](../environments/quetzalcoatlus_northropi/README.md#train-the-aerial-behaviors)
with an 800-decision default. These tasks are available in the SB3 notebook and **Train a model**.
The [aerial notebook](../notebooks/aerial_training.ipynb) plots the policy against fixed wing
controls and [Train aerial PPO](../.github/workflows/train-aerial.yml) can run the sequence
through your target task. The [Colab CLI](../deploy/colab/README.md#train-a-glider) also
accepts a named behavior.

The land curriculum covers seven species and two additional robot embodiments.
All four stages support PPO and SAC. T. rex Recover inherits Hold's SAC settings,
which have yet to be validated in full training. The land gates and checkpoint
pairs described below apply to these nine models.

## Train in Colab

1. Open the [SB3 training notebook in Colab](https://colab.research.google.com/github/mesozoic-labs/mesozoic-labs/blob/main/notebooks/sb3_training.ipynb).
   In section 2, **Configuration**, choose `SPECIES`, `EMBODIMENT` and the
   `BEHAVIOR` from the table.
2. Check `ALGORITHM`, `SEED` and `USE_GOOGLE_DRIVE`. Choose `MODE = "preflight"`
   to check settings without training, or `MODE = "train"` to run PPO.
   Enter a short budget in `TOTAL_TIMESTEPS` or leave it blank for the default.
   Full Hold runs can take hours.
3. Select **Runtime → Run all**. Grant Drive access if prompted. Colab sets up
   the runtime, runs the selected task and displays results.

For a swimmer, keep `RUN_KIND = "certify"` and Drive enabled to reuse prior runs.
Each attempt needs a fresh run ID. Hold starts from scratch. For later tasks,
`TRUNK_FROM = "auto"` finds a passing prerequisite in the same model's `ppo/` folder.
To pin one, enter its run ID. Leave `CHECKPOINT_PATH` blank and plant overrides off.
For a short independent check, use `RUN_KIND = "screen"` and `TOTAL_TIMESTEPS = 5120`.

For an interactive terminal, see the [Google Colab CLI launcher](../deploy/colab/README.md).
It runs the notebook at a pinned commit and supports Drive-backed progress checks.
For a [swimmer campaign](../deploy/colab/README.md#train-a-swimmer), check `passed` in
`certification.json` before advancing. A receipt confirms that the report was saved.

## Train with GitHub Actions

1. Open the repository's **Actions** tab and select
   [**Train a model**](../.github/workflows/train.yml). Choose **Run workflow**.
2. Select a branch, species and embodiment. Enter the behavior from the table,
   or leave it blank to use that model's first behavior. Choose a seed.
3. Use `preflight` to check the selection, then start a new run in `train` mode.
   For a quick check, set a short step budget. A blank budget uses the model's
   default, which may exceed the 320-minute training timeout.
4. Open the completed run and download `training-<run_id>-<attempt>` under **Artifacts**. It
   contains `console.log` and the [run directories](DRIVE_LAYOUT.md). Download it
   within 14 days. In a public repository, anyone signed in to GitHub can
   download these files.

For swimming certification, run on `main` with `run_kind=certify`. Read the verdict in
`reports/summary.md` or `certification.json` before starting the next behavior. A successful
workflow can still report a failed gate.

- Leave `parent_run` blank for the first Hold. For later stages, copy the numeric ID from
  `/actions/runs/<id>` of a successful **Train a model** run on this repository's `main`
  branch. Its artifact must contain the passing prerequisite. You can also supply this ID
  on a repeat Hold to restore seed history.
- The workflow restores this model's `ppo/` folder. Leave `trunk_from=auto` or enter
  the prerequisite's training run ID inside that folder.
- For an independent swimming task, choose `run_kind=screen`, leave `parent_run` blank
  and keep `trunk_from=auto`. For other models, leave all three controls at their defaults.

## Run the same session from a terminal

From the checkout, install `python -m pip install -c constraints.txt -e ".[train,viz]"`.
Use the same species, embodiment and behavior as in Colab. These commands
check settings without training.

```bash
python -m environments.shared.train --species compsognathus_longipes --embodiment anatomical \
    run --mode preflight --behavior hold
python -m environments.shared.train --species stegosaurus_stenops --embodiment anatomical \
    run --mode preflight --behavior locomote
python -m environments.shared.train --species keuppia_levante --embodiment anatomical \
    run --mode preflight --behavior hold
python -m environments.shared.train --species quetzalcoatlus_northropi --embodiment anatomical \
    run --mode preflight --behavior glide
```

Change `--mode preflight` to `--mode train` to train. Use `run --help`
after the model flags for all controls. The CLI takes the form's setting
names in lowercase with hyphens. For example, `RUN_KIND = "screen"` and
`TOTAL_TIMESTEPS = 65536` become `--run-kind screen --total-timesteps 65536`.
Leave a flag out to use the same default as the form.

| Notebook action | Arguments after `run` |
| --- | --- |
| Train with clean land videos only | `--behavior hold --no-replay-dashboard` |
| Train a behavior | `--behavior hold --algorithm ppo --seed 42` |
| Start land recovery from a certified Hold run | `--behavior recover --trunk-from HOLD_RUN_ID` |
| Start Locomote from a certified Recover run | `--behavior locomote --trunk-from RECOVER_RUN_ID` |
| Start Follow Direction from a certified Locomote run | `--behavior follow_direction --trunk-from LOCOMOTE_RUN_ID` |
| Resume a land stage | `--mode resume --behavior hold --run-id RUN_ID` |
| Screen one swimming task independently | `--mode train --run-kind screen --behavior recover --total-timesteps 5120` |
| Continue a swimming screen | `--mode resume --run-kind screen --behavior hold --checkpoint-path POLICY.zip --total-timesteps 5120` |
| Train one land stage as a probe | `--mode manual --stage-override hold --run-kind screen --total-timesteps 65536` |
| Rebuild missing land media | `--mode repair --behavior hold --run-id RUN_ID` |
| Publish recorded land results | `--mode publish --behavior hold --run-id RUN_ID` |
| Read a saved report | `--mode view --behavior hold --report-dir /absolute/path/to/run` |

Replace the example values with the original settings when reopening a run.
For a land curriculum run, match the run tree, seed, algorithm, behavior and budget.
Use `--trunk-from` for a prerequisite run and `--retrain-from` to retrain
part of a chain. With a manual land checkpoint, pass both `--checkpoint-path`
and `--manual-vecnorm-path`. For swimmers, quote the evaluation seeds as
in `--eval-seeds "9001 8006"`. Use `--no-record-forces` to disable force
recording.

Each invocation starts a fresh session with local storage. The CLI prints
media paths. Drive mounting, inline display and runtime disconnect are
notebook controls. For the land curriculum, both interfaces save evidence
before stopping on a failed training gate. The CLI then exits with a nonzero status. In `manual`
mode a failed gate is a recorded probe outcome.

The land curriculum also supports `train`, `curriculum` and `eval` for
individual stages, custom output paths and TOML overrides.
Use `run` for the notebook's managed layout, publication and report verification.

For land models, use a [certified Hub download](MODEL_HUB.md#select-a-seed-and-train-the-next-behavior)
as an absolute `--trunk-from` path to start from another team's checkpoint.

### Train the full land curriculum locally

```bash
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
    curriculum --algorithm ppo
```

The default target is `follow_direction` (alias `follow`). Use `--target hold`,
`--target recover` or `--target locomote` to stop earlier. The trainer reads
`stages.toml` and uses each stage's configured budget. It stops on a failed
gate. Add `--trunk-from auto` to search sibling runs for compatible passed
stages. Keep all original runs available so the trainer can verify the
checkpoint and matching normalization statistics at each handoff.

For a short setup check, target Hold or use the notebook's quick test.
Changing the Hold or Recover task with an environment override can invalidate
the reference used to score recovery.

## Updating a saved notebook

Use the notebook and training code from the same Git revision. The current
Colab setup requires `notebook_support/colab/install.py`. To rerun a historical
experiment, open the notebook at the experiment's recorded commit and set
`REPO_REF` to that commit. Review the following changes before copying settings
into the current notebook.

| Earlier setting | Current control |
| --- | --- |
| `quick_test=True` | Select `RUN_KIND = "quick_test"` and clear the land model's budget. |
| `repair_media`, `publish_run` | Choose `MODE = "repair"` or `MODE = "publish"` on the form. |
| `resume_stage`, `manual_node` | Choose the mode and set `STAGE_OVERRIDE`. |
| `manual_load_path`, `checkpoint` | Set `CHECKPOINT_PATH` in the chosen mode. |
| `decisions`, `manual_timesteps` | Use `TOTAL_TIMESTEPS`. The old default of 512 applied to swimmers. Leave the field blank for a land model's default. |
| `workers` | Use `EVAL_WORKERS` for swimmer evaluation. |

Current land curriculum training requires a managed run with `"artifact_layout": "stages/v1"`
and `"report_layout": "run/v1"` in its provenance. For an older run, use
`MODE = "view"` to read its results or the original revision to resume it in
place. Start a fresh run ID to train with current code. Keep the original
provenance, checkpoint pairs and manifest intact.

For land training, the policy and normalization file must both identify the
plant. Resume and warm-start checkpoints must carry an intact v3 task
fingerprint. Use the original checkout for checkpoints with missing metadata
or an incompatible [policy interface](PLANT_CONTRACT.md).

For swimmers, use an archive that records the species, behavior and plant
fingerprint. For an independent fin swimmer screen, run
`python -m environments.shared.motion.train_marine nanaimoteuthis_haggarti --behavior hold`.

The Drive summary exports audited results. Use the audit to locate older
runs whose results cannot be verified. The replay cell looks in each stage's
`replays/` directory. Open loose videos directly. If you need to restore a
verdict, check the [evidence requirements](RESULT_BUNDLES.md) before using
`backfill_gate_verdict`. An unbound evaluation CSV or a training curve cannot
establish which checkpoint pair passed.

## Run all or work section by section

Choose `MODE` in section 2 before selecting **Run all**. The same sections
serve every model. The notebook checks whether the selected model supports
the requested action and options. Leave unused controls at their defaults.

| Mode | What runs |
| --- | --- |
| `train` | Prepare the selected behavior, train it in section 6 and inspect the results in section 8. |
| `preflight` | Check the setup, run plan and applicable baselines without training or disconnecting. |
| `resume` | Continue an interrupted land stage or train a swimming screen from a checkpoint. |
| `repair` | Regenerate missing figures and replays for an existing run in section 6. |
| `publish` | Rebuild a bundle from recorded verdicts in section 6. |
| `manual` | Train a single stage with the controls in section 7. |
| `view` | Open the saved results at `REPORT_DIR` without loading a policy. |

For an interactive session, turn off `AUTO_DISCONNECT`. Run setup in section 1,
run section 2 through the settings check, then run sections 3 and 4 in order.
Inspect the resolved run, settings and preflight output before continuing.
Preflight can create a run directory and save baseline records. Use `view`
to inspect an existing run read-only.

For `resume`, run section 5 before section 6. For `train`, `repair` or
`publish`, run the corresponding cell in section 6. For `manual`, go straight
to section 7 after preparation.

For `train`, `resume` and `view`, section 8 separates evaluation or the
saved summary, curves, replays and verification. To revisit a plot, repeat
just that cell. Run verification last before using section 9 to disconnect.
To change the model, behavior or mode, rerun configuration and the
preparation cells before starting another task.

### Inspect a run from Python

Turn off `AUTO_DISCONNECT` to keep the working values available after a run.
Choose `MODE = "preflight"` to inspect a new experiment before training.

| Section | What to inspect |
| --- | --- |
| 3. Plan | `PLAN` lists the target and any prerequisites in order. `RUN_DIR` is set when available. `CHECKPOINT_SOURCES` lists existing stage directories. The trainer still has to verify each candidate. |
| 4. Settings | `RECIPES` shows the optimizer, parallelism, full rollout size and budget. `ENV_SETTINGS` and `EVAL_SETTINGS` give the environment options, evaluation schedule and seeds. `CHECKS` and `BASELINE` hold the preflight results. |
| 5. Resume | `RESUMED` identifies the intact periodic checkpoint, matching normalization file and remaining steps when a stage continued in place. |
| 6. Training | `STAGE_RESULTS` records the actual decision and selected checkpoint. `STAGE_METRICS` contains each stage’s measurements. A reused prerequisite can keep its metrics in the earlier run. |
| 8. Report | `EVALUATION` identifies the policy, metrics and whether the evaluation was live or recorded. `plots` and `replays` contain individually selectable items. |

For example, after section 4, inspect the target's settings with

```python
target = PLAN[-1].id
print(RECIPES[target]["hyperparameters"])
print(ENV_SETTINGS[target])
print(EVAL_SETTINGS[target])
```

These dictionaries are snapshots. Change the forms in section 2 and rerun
the preparation cells to change the experiment. A stage that reuses an earlier
policy keeps its original recipe. When continuing from an archive the notebook
reads numeric settings from the checkpoint without executing serialized schedules.

**Try a control input.** In the rollout cell, set `PROBE_STEPS = 10`. Leave
`CONTROL_INDEX = None` to try neutral controls. To try the first control, set
`CONTROL_INDEX = 0` and choose an in-range `CONTROL_VALUE`. Each probe creates
and closes its own environment and stops when the episode ends. Inspect
`rollout[-1]["info"]` for the last transition. Edit `PROBE_METRICS` to compare
measurements without running the probe again.

**Follow the run.** The `on_progress` function in section 4 receives updates
during training. It keeps 500 recent snapshots in `PROGRESS` and the last one
for each stage in `LAST_UPDATE`. `PRINT_EVERY_PERCENT` controls how often it
prints within a phase. The counter includes work already done on a resumed
checkpoint. The latest saved checkpoint can differ from the one selected by
evaluation. Check `STAGE_RESULTS[target]["checkpoint"]` after section 6.

**Inspect the selected policy.** `EVAL_EPISODES` sets the number of episodes
for a fresh diagnostic evaluation, defaulting to 30. Changing it leaves the
training schedule, checkpoint selection and certification criteria intact.
Recorded results retain their original trial counts, including when using
`view`. Inspect `EVALUATION["metrics"]` for the complete set. Use
`[item.label for item in plots]` to see available labels. Set `PLOT_FILTER` or
`REPLAY_FILTER` to part of a label, or call `.show()` on an individual item.
`REPLAY_LIMIT = 1` shows the first matching trial.

## Find or reopen results

With Drive enabled, runs go under `/content/drive/MyDrive/mesozoic-labs/logs/`.
Copy the absolute **run directory** from the notebook output. The
[Drive layout](DRIVE_LAYOUT.md) describes the files and directories.

Every trainer defaults to `<species>/<embodiment>/<tree>/<run_id>/`.
A PPO screen for any species uses `ppo_screen` as its tree.

- For a land curriculum, open the run's `README.md` for links to `reports/summary.md` and the
  `reports/index.json` file inventory. The model's `reports/INDEX.md` links
  to all run pages, including older runs whose pages live under the model.
- For Stegosaurus and Quetzalcoatlus, open the run directory under
  `<species>/anatomical/ppo_screen/` for the saved policy and evaluation.
- For a [swimming run](DRIVE_LAYOUT.md#swimming-runs), open `reports/summary.md`.
  Certification runs under `ppo/` also include `certification.json` and, on a pass,
  `policy.zip`. Independent runs under `ppo_screen/` include `screen.json`.

For models that support reopening a report, select the original model and behavior, choose `MODE = "view"`
and paste the absolute path into `REPORT_DIR`. Use the directory **above**
`reports/`, `stages/` and `publication/`. Select **Run all** to display the saved summary
and available figures. For the land curriculum, the notebook opens the run's
`reports/summary.md` when available and falls back to `training_summary.txt`.
Viewing does not load a policy, train or evaluate it.
Clear `REPORT_DIR` before switching back to `train`.

For a new land curriculum run, inspect a locally trained hold in
`stages/01_hold/`. Its `training/progress.json` shows the latest evaluation.
`checkpoints/handoff_choice.json` names the selected policy and its matching
normalization file. `evaluation/gate_verdict.json` records the decision.
For a reused hold, check `ancestors/hold/ancestor.json` for the source run.

After a bundle save, `publication/collected_results.csv` holds the stage rows
and `publication/artifact_manifest.json` records the bundle status. Look for
`publication/summary.json` when at least one deliverable is certified.
Older runs may keep stage records and result files in different places.
The [layout table](DRIVE_LAYOUT.md#the-run-level) shows how to find them.

With `AUTO_DISCONNECT = True`, Colab flushes Drive writes before releasing a
training runtime. A failed certification gate can also release the runtime
after saving its results. An interrupted run or unexpected error stops **Run all**
before the final disconnect step. Preflight, viewing, repair, publication
and manual training leave the runtime connected.

Turning off `USE_GOOGLE_DRIVE` stores results in the checkout's `logs/`
directory on the VM. Automatic disconnection stays disabled once a run uses
that disk. Save those files elsewhere before ending the runtime.

### Choose clean videos or dashboards

Each land stage keeps the ordinary camera MP4 for the selected and final
checkpoints. Hold and Recover also keep the side and front views. By default,
the recorder adds a separate dashboard MP4 and a CSV with one row per frame.
The dashboard uses the same rollout, seed and playback speed as the clean video.

To save only clean videos, clear **REPLAY_DASHBOARD** in section 2 of the
notebook or add `--no-replay-dashboard` after `run` on the command line.
This example trains Hold and saves only clean videos.

```sh
python -m environments.shared.train --species velociraptor_mongoliensis --embodiment anatomical \
    run --behavior hold --no-replay-dashboard
```

Use `--replay-dashboard` to turn the extra videos back on. When neither
flag is given, the CLI reads `MESOZOIC_REPLAY_DASHBOARD` (1 by default, 0 for
clean only). In Python, pass `dashboard=False` to `record_stage_video`.
The setting applies when recording, including replays regenerated during repair.
Changing it leaves existing files, training and certification unchanged.

Open `reports/<stage_dir>/replays/` or use `REPLAY_FILTER` in the notebook.
Look for `selected_dashboard` or, for Recover, `selected_recovery`.

| Stage | What to watch |
| --- | --- |
| Hold | Watch the overhead path from reset and the drift trace. Compare pitch, roll and height with the load under each foot. |
| Recover | Follow the force arrow, then watch the animal return to its posture limits and stay there. The dashboard requires the verified frozen judge. |
| Locomote | Compare target speed and heading (blue) with the animal's response (green). Look for two landings of the same foot to measure a stride. |
| Follow Direction | Amber ticks mark changes to the command. Compare the heading indicators, overhead path and time on target after each change. |

The cursor marks the current frame. Pale strips show feet in contact with the
floor. Missing measurements appear as a dash or question mark. The dashboard
describes this episode. Use the stage evaluation report for certification.
See the [replay layout](TRAINING_ARTIFACT_PRESENTATION.md#shared-replay-layout)
for measurement definitions and filenames.

### Reading a Recover result

Use the **Curriculum Gate** section of `stage_summary.txt` for the selected
checkpoint. A successful episode reaches the horizon without a terminal
failure and recovers every scored push, with at least one scored push.
The report separates survival, push counts and episode success. Later pushes
have fewer observations when an animal falls early. Compare controllers
on matched episode seeds before comparing their per-push rates.

Before training, the trainer tests whether a hypothetical perfect policy
can meet the confidence bounds against the two frozen controls. If this
fails, inspect the task, measured posture limits and controls before
scheduling another run. More training on that frozen panel cannot help.
A new freeze with a Hold pair also runs the moving Hold parent on the
same pushes. The report counts seeds gained and lost relative to Hold.
This third comparison is diagnostic and adds one panel of inference.
For each frozen control, the summary gives the number of successful
episodes, matched gains and losses, and the lower confidence bound on
the difference. Both bounds must meet the required paired gain.

In a structured run, look under `stages/02_recover/evaluation/` for the
following files. Older layouts keep them in the stage directory.

| File | Contents |
| --- | --- |
| `recovery_episodes_policy.csv` | One row per reset seed with the safe mask, survival and termination reason. |
| `recovery_shoves_policy.csv` | The subset of pushes the gate scored. |
| `recovery_events_policy.csv` | All scheduled onsets before the horizon, including late and unreached pushes, with force, impulse, timing, failed checks and motion measurements. |
| `recovery_episodes_hold.csv`, `recovery_shoves_hold.csv` | Moving Hold parent under pushes, where available. |

The policy events file uses zero-based control indices. Force acts over
`[start_step, end_step)`. The inclusive deadline applies to entry. Confirmation
occurs on the last sample of a continuous dwell. A breach restarts the dwell.
`blockers` counts samples outside each posture limit during the judging window.
A partial pulse has fewer `delivered_steps` than its scheduled duration. A late
push cannot fit even an immediate dwell before the horizon. It can affect
survival, but its recovery outcome stays blank. An unreached push follows an
early stop. `overlap` identifies the next push arriving before confirmation or
the end of the allotted interval. The original judge still evaluates the
entire window.

Motion measurements start at the pre-push root position and stop at the
earliest of confirmation, end of the judging window, next onset or episode
end. This avoids double-counting motion during overlapping attempts. The
events file also shows drift from reset at each onset and net movement
from confirmed dwell to the next delivered push when a gap exists. The
report groups pushes into 90° world sectors centered on ±X and ±Y and
separates force magnitudes. Airborne time comes from substeps with every
leg unloaded. Debounced floor contacts yield touchdowns and paired landings
within the gait recorder's 20 ms merge window. Fore and hind pairs count
separately on quadrupeds. Peak floor load includes all body contacts.
Peak landing load samples that total on touchdown steps only. Both use
nominal body weights. These describe how a posture was recovered and do
not add pass thresholds.

With figures enabled, open `figures/recovery_panel.png` in the stage reports
for a lane per seed. The upper strip shows the force pulse. The lower strip
shows delay to entry, confirmed dwell or a missed window. Crosses mark early
endings and falls. The notebook's saved charts include this figure.

With replays enabled, the ordinary, side and front views stay clean for
selected and final checkpoints. With dashboards enabled, `*_recovery.mp4` and
`*_recovery.csv` share the same simulation, reset seed and control clock.
During a push, MuJoCo renders the diagnostic frame again with a blue 3D
arrow. A thin vertical line connects its tail to the point of application,
normally the pushed body's center of mass. The arrow points along the force.
Its length is fixed per model and can appear shorter when seen end-on.
Read the force in newtons beside the push number.

The CSV records the physical force origin in world meters, the raised
tail height (`arrow_start_z_m`) and the arrow tip. `force_arrow_rendered`
records whether MuJoCo rendered the extra geometry. If the renderer
cannot add it, the replay retains the clean frame and the force readings.
The blue dot on the overhead compass shows force direction even if the
body hides the arrow. The white dot shows drift from reset. Read the
distance since the most recent push beside it.

In the timeline, pale strips track floor contact for each
limb and amber ticks mark paired touchdowns. Posture readings turn
red outside their limits. The episode result covers the whole replay,
including any fall after the last successful recovery.
Filter on `recover_selected_recovery` to see the selected diagnostic view.
The recorder needs a verified frozen judge. If it cannot load one, it keeps
the clean views and logs a warning. A missing foot reading is unknown.

When matching policy telemetry exists, extra single-camera clips labeled
`selected_seed_<seed>` replay the slowest successful entry from a passing
episode and the first missed push (or first failed episode). A panel
containing only successes or only failures supplies just one example.
These are new rollouts. Read the original CSVs for certification even
if a replay diverges. The illustrations, additional camera passes and
encoding take extra time, especially with software rendering.

#### Compare push locations

After the verdict, the selected land policy receives the same push schedule
at three locations per seed. Eight extra seeds start at 14042, shifting the
block if needed to avoid the standard panels. These 24 diagnostic episodes
leave training, checkpoint selection and certification unchanged.

The center push acts at the pushed body's center of mass. Forward and rear
pushes use equal offsets along the body's local X axis, each half the shorter
distance from the center of mass to the front or rear trunk surface. The
force stays fixed in world coordinates during each pulse. Each physics
substep adds the torque `r × F` from the rotating offset.

Read `evaluation/recovery_location_report.txt` for survival, successful
episodes, recovered pushes and gains or losses against center on paired seeds.
In `figures/recovery_locations.png`, each column compares one seed. Positive
values mean more peak absolute yaw than the center push. Early falls shorten
the observation period.

`recovery_location_probe.json` records the diagnostic setup.
`recovery_location_episodes.csv` measures rotation from reset and
`recovery_location_events.csv` measures it from just before each push.
Both use degrees with continuous yaw. Offsets use local coordinates in
meters. For a delivered push, the event records the world application
point (m) and torque vector (N·m) at the first control sample. Peak torque
is the largest magnitude sampled at the last physics substep of each
control interval.

With replays enabled, filter on `selected_location_` for one matched trio
when all three trials on a seed receive a push. Compare `center`,
`forward_torso` and `rear_torso` at the same seed and simulation time.

### Compare Hold across training seeds

All nine anatomical models with a Hold task make 100 decisions per second. Hold lasts 10 seconds.
After selection, full land reports and swimmer runs with an eligible checkpoint
replay that policy and zero action for up to 20 seconds on the same starts.
This diagnostic leaves selection and certification unchanged. Land trials cover
six headings. Swimmers use both physics steps and retain their depth and tilt limits.

Read `hold_gate_probe_endurance.txt` in the Hold stage’s `evaluation/` directory
or the swimmer’s `reports/`. To compare the matching JSON files, pass run roots
for land and independent screens, or `stages/01_hold/` for a swimming certification run.

```bash
python -m environments.shared.scripts.compare_hold_endurance run_42 run_60 run_80
```

Check early stops before comparing displacement over the last 16 seconds.
Alternating action RMS measures reversals every decision. The separate 25 Hz
measurement tracks the original frequency even after a change of control rate.
Only paired full trials contribute to the medians. Each training seed counts once.
Start fresh after a control rate change. A fixed decision budget covers less
simulated time at a higher rate.

## Shared behavior definitions

[The standard sequence](../environments/shared/behaviors.py) is Hold → Recover →
Locomote → Follow Direction. Each model supplies its controls, rewards and success
criteria. Land models select the default graph with `template = "standard"` in
`stages.toml`. Append a `[[stages]]` entry with its own `warm_start_from` and config
to add a behavior. To replace the graph, omit the template and declare every stage
explicitly. Both forms use the same file, dependency and legacy number checks.

For swimming, set `timesteps`, `certification_seeds` or `mechanical_work_weight`
in a behavior table such as `[recover]` in that animal's `swim.toml`. An omitted
non-Hold budget uses one rollout. The default replication requirement is two seeds.
The [paired gate](../environments/shared/motion/swim_gate.py) defines the tests
specific to open water.

## Advanced settings

Leave `TOTAL_TIMESTEPS` blank in section 2 to use the default training budget.
Land and swimming Hold use 11,000,000 steps. For other behaviors, the land
curriculum uses each stage's configured budget and swimmers use 5,120 steps in Colab.
The walk and glide budgets come from
[`walk.toml`](../configs/stegosaurus_stenops/anatomical/walk.toml) and
[`glide.toml`](../configs/quetzalcoatlus_northropi/anatomical/glide.toml).
In the land curriculum,
`RUN_KIND = "quick_test"` with a blank budget runs 50,000 steps per stage.

For Stegosaurus and Quetzalcoatlus, leave advanced settings at their defaults.
Their PPO trainers save and evaluate the final policy. The checkpoint intervals,
evaluation frequency and stage settings below apply to the land curriculum and swimmers.

For a custom budget, enter a positive integer. A quick test has a fixed
budget and rejects a custom value. The budget applies to each stage
that trains and counts SB3 steps across all parallel environments combined.
Reused stages consume no steps. PPO rounds up to a
complete rollout. Section 4 shows the rollout size and rounded budget.
For example, with four environments and 1,024 steps per environment, PPO
rounds a request for 10,000 steps up to 12,288.

Set `CHECKPOINT_EVERY` to a positive interval in training steps. Leave it blank
for 100,000 steps on a full land run, 10,000 on a land quick test or
16,384 on a swimmer. For land curriculum training, the interval rounds down to a multiple of `N_ENVS`, with a minimum
of one step per environment. Only swimmers accept zero to skip intermediate
saves. Section 4 shows the interval in timesteps. Swimmers save after the
PPO update that reaches or crosses each threshold. For example, with a
5,120-step rollout and a 50,000-step interval, the first intermediate save
occurs at 51,200 steps if training continues. The final policy is saved
separately.

`EVAL_FREQ` controls how often to evaluate during training. For example,
set both `CHECKPOINT_EVERY` and `EVAL_FREQ` to `50000` to save and evaluate
every 50,000 steps. The managed CLI and Batch accept
`--checkpoint-every 50000 --eval-freq 50000`. Leave `EVAL_FREQ` blank to
use the stage default. Swimmers evaluate at every save, so an explicit
evaluation interval must match the save interval.

For the land curriculum, `RUN_KIND` selects the run directory. The default
`certify` uses `<algorithm>/`, `screen` uses `<algorithm>_screen/` and
`quick_test` uses `<algorithm>_quick_test/`. This keeps screens and quick
tests out of automatic checkpoint and replicate selection for certification.

Before opening a land certification run, the CLI and notebook check every
training rank (`SEED + rank`) and the checkpoint ranking seed
(`SEED + 1000`) against the held-out panels. Hold and recovery reserve
3042–3081. Command tracking may use later seeds to cover both moving and
standing episodes. For example, `SEED = 2042` would rank checkpoints on
3042. Use the default `42` or choose a different non-overlapping seed.

To use a saved recipe, show the code for **Choose a species, embodiment
and behavior** in section 2 and replace `ADVANCED = {}` with one of the examples below.
Use lowercase [setting names](../notebook_support/sb3/session.py). An override
takes precedence over its form field. Reset `ADVANCED` to `{}` when switching tasks.

```python
ADVANCED = {"run_kind": "quick_test"}
```

| Option for the land curriculum | Default | Use |
| --- | --- | --- |
| `run_id` | `""` | Open a timestamped run or reuse the active run in the same runtime and run tree. Use a new ID for a new attempt. |
| `run_kind` | `"certify"` | Choose `"certify"`, `"screen"` or `"quick_test"`. |
| `run_label` | `""` | Record a free-text label alongside the recipe. |
| `trunk_from` | `"auto"` | Choose an earlier run for certified ancestors. A run ID or absolute path pins one. An empty string disables cross-run reuse. |
| `retrain_from` | `""` | Train this stage and all subsequent stages in the selected behavior's chain. |
| `n_envs` | `4` | Set the number of parallel training environments. |
| `verbose` | `0` | Use `1` for progress or `2` for debugging. |
| `critic_phase` | `False` | Leave off for new runs across all species and stages. Opt in only for a PPO experiment. The switch gives timing inputs to the critic on stages with timed rewards. It skips stages without timed rewards, including T. rex Hold under [Arm M](NEXT_STEPS.md#3-recommended-training-sessions). On resume, keep the original setting and revision. |

A new explicit ID can contain letters, digits, underscores and hyphens.
An existing ID reopens that run for the selected model, algorithm and run
tree. Restore the original `RUN_KIND` when reopening a screen or pipeline
check. Use the [run ID rules](DRIVE_LAYOUT.md#run-ids) to diagnose
a collision.

### Set a mechanical work penalty

Each species and behavior in the land curriculum and the swimming tasks can opt in independently. The default for
`mechanical_work_weight` is zero. For a land curriculum model, edit the existing
`[env]` table in its stage or behavior recipe. For example, to charge only
anatomical Triceratops during Locomote, add this line to
[`locomote.toml`](../configs/triceratops_horridus/anatomical/locomote.toml).

```toml
mechanical_work_weight = 1.0
```

Use a finite, nonnegative number. The example is illustrative. A child
stage or behavior does not automatically inherit this weight. On a live
command stage, `[commands.stand_weights]` can override it for a stop.
Changing the weight changes the training task, so start a fresh run.

At each physics substep, sum the absolute power of each actuator and multiply
by the substep duration in seconds. Braking and driving both count. Each
control step records the sum in joules as `mechanical_work_j`. The reward
includes the following term, even if a foot lifts.

```text
reward_mechanical_work = -min(mechanical_work_weight × mechanical_work_j / (body_weight_N × home_height_m), 0.12)
```

Body weight uses the current animal mass, including randomized mass or payload.
Home height is the root height in the home keyframe. This term leaves command
authority, the squared-action cost and checkpoint selection rules unchanged.
For a recipe using the [existing Hold penalty](TRAINING_ARTIFACT_PRESENTATION.md#hold-effort-and-command-authority),
set `hold_work_weight = 0.0` before switching to the generic term. The
environment rejects charging both on the same step.

For [swimmer training](../environments/shared/motion/SWIMMING.md), put the weight under
the behavior in `configs/<species>/anatomical/swim.toml`. Swimmers use
their depth tolerance in place of standing height. Their evaluation screens
retain the original scoring rules.

### Reuse or retrain a stage

For the land curriculum, the default stage budgets and gates come from the files named in
`configs/<species>/<embodiment>/stages.toml`. The trainer checks archive loading
and measures the zero-action baseline. This baseline checks only 0° for a hold
whose certification requires six headings. Review the stage requirements,
foot loads, contact and drift. The trainer ranks checkpoints on one set of
reset seeds and certifies the chosen checkpoint on a separate set. A seed
counts as clean only when it passes every required heading.

Section 6 shows the recorded hold result and available robot drive warnings.
These warnings are advisory. For details, see `evaluation/gate_verdict.json`
and `evaluation/hold_heading_report.json` in the hold stage. Preserve previous
verdicts and completed bundles.
An older single-heading hold needs fresh checkpoint selection and six-heading
certification with matching normalization statistics. Resuming an interrupted
budget or backfilling a verdict cannot supply missing trials.

In the land curriculum the order is **Hold → Recover → Locomote → Follow Direction**.
Use a fresh session for each behavior. Set `BEHAVIOR` to `"hold"`, `"recover"`,
`"locomote"`, then `"follow_direction"`. Each stage needs its immediate
predecessor to pass. Hold teaches stable standing, Recover adds pushes,
Locomote adds one command per episode and Follow Direction changes it mid-episode.

The trainer automatically looks for compatible certified ancestors. To pin a
parent, use its run ID as `trunk_from`. For example, to train Locomote from
a particular Recover run, set these fields with your own run IDs.

```python
BEHAVIOR = "locomote"
ADVANCED = {"run_id": "locomote_seed42", "trunk_from": "recover_seed42"}
```

**Migrating older runs.** A Locomote checkpoint trained directly from Hold
skips Recover. Keep that archive for comparison and start a new Locomote run
from a certified Recover, then retrain Follow Direction. Existing Hold and
Recover runs can still qualify if their tasks, gates, checkpoint pairs and
parent records match. Use stage IDs when selecting checkpoints. The legacy
integer `2` still means Locomote even though its new directory is `03_locomote`.

To deliberately retrain the whole chain, choose a fresh `run_id` and set
`"retrain_from": "hold"`. Completed bundles are immutable. The
[behavior recipes](https://mesozoiclabs.com/docs/training/recipes) explain
certification and reuse.

The curriculum processes each stage in order.

1. **Reuse** an eligible certified stage with the expected parent and task.
2. **Judge** a finished but unjudged stage in this run before consulting the trunk. A recorded ancestor stays in its original run.
3. **Train** the requested stage when no usable result exists. A missing prerequisite stops a normal run unless you explicitly retrain it.

In the land curriculum, `recover` trains for three million steps by default.
Preflight shows the horizontal push magnitude in newtons. Before training,
the trainer uses a registered posture reference where available. Otherwise
it measures 20 quiet episodes with the certified Hold checkpoint and saves
the samples in the Recover stage's `config/recovery_reference.json.gz`.
Pin the same Hold parent across training seeds to compare against the same
measured limits. The trainer evaluates two controls on identical pushes,
one holding the home pose and one holding a fixed pose derived from the
selected Hold policy. To pass an episode, the policy
must regain and maintain stable posture after each judged push and finish
the episode. The gate compares its success rate with both controls.

The five newly enabled land species share settings in
`configs/recover_defaults.toml`. Each model inherits its own Hold settings
and specifies its push strength. Check the controls before treating these
settings as comparable challenges across species. On [Velociraptor physics r7](KNOWN_ISSUES.md),
the zero-action control may recover too often for a policy to beat it by
the required margin. Inspect the frozen control scores against the measured
Hold limits before committing to a full training budget. A failed Recover
blocks both Locomote and Follow Direction.

For the land curriculum, `locomote` follows a heading and speed command. It mixes
forward cruises at 0.5–1 times the model's cruise speed with about 15% stationary
episodes. The initial heading is within 15° of the spawn heading. Cruise commands
ramp from a quarter of their range over two million steps. The
`command_tracking/v1` gate evaluates both cruising and stopping.

For changing headings, train `follow_direction` (recipe `follow`) in a new
run after `locomote` certifies. Keep `TRUNK_FROM = "auto"` or pin the
locomote run. The plan includes all four stages. On
flat ground, speed and heading commands change every 5–7 seconds and include
stops, restarts and turns of up to 30°. The follow profile of
`command_tracking/v1` scores tracking and settling after a change.
Its thresholds are provisional.

### Resume an interrupted PPO stage

If you interrupt training, the notebook leaves the last periodic checkpoint
in place and skips the final save. For a land curriculum model, the default interval
is 100,000 steps on a full run or 10,000 on a quick test. Work after
the most recent intact checkpoint has to be
repeated. If none exists, start a new run.

Use a fresh runtime and select the original model, behavior, algorithm and
seed. Choose `MODE = "resume"`, restore the original training options and
set `RUN_ID` to the interrupted run. Copy `TRUNK_FROM` from its `trunk_run.json`.
Leave `RETRAIN_FROM`, `RUN_LABEL` and `CHECKPOINT_PATH` empty. In section 2,
leave `STAGE_OVERRIDE` blank to resume the selected behavior. If training
stopped during a prerequisite, enter that stage's ID or number instead.

Keep the original `RUN_KIND`, `TOTAL_TIMESTEPS`, `CHECKPOINT_EVERY` and `EVAL_FREQ` settings.
In-place resume subtracts the steps already saved in the checkpoint from the
original stage budget. Keep `CRITIC_PHASE` and the optimizer settings unchanged.
The trainer checks the recorded recipe digest (`hyperparameters_sha256`)
and the task before writing. It keeps the original label and load lineage.
Each successful load adds an entry to `run.resume_sessions`. Rewriting
the diagnostics preserves the previous file
as `diagnostics.prior_<UTC>.npz`.

Check warnings in section 5. If `provenance.json` records a different target,
stop before section 6 and restore the original behavior. If the recorded
commit differs from `REPO_REF`, the remaining training uses the current checkout.
Only pin the original revision in section 1 if it supplies compatible notebook
helpers. An older notebook may lack the checks that protect existing records.

For a saved recipe, select `MODE = "resume"` on the form and use
`stage_override` in `ADVANCED`.
Remove any `retrain_from` or `run_label` overrides.

```python
ADVANCED = {
    "run_id": "locomote_seed42",
    "stage_override": "locomote",
    "trunk_from": "20261211_150000",
}
```

Select **Run all**. The trainer uses the newest intact periodic checkpoint
and matching VecNormalize file, finishes the remaining budget and judges the
stage. It rejects a changed task or recipe, a replaced trunk for recorded
ancestors and a stage that the run only reused. An intact final pair or an
existing verdict skips further training of that stage.

For a run that predates `trunk_run.json`, pin the original trunk from the
run output or the closest reused ancestor's `ancestors/<stage>/ancestor.json`.
An empty `trunk_from` is appropriate when the run trained all its own stages.
For interrupted SAC training, start a fresh run and reuse any certified
ancestors. A saved SAC policy lacks the replay buffer needed to continue in place.

Keep the checkpoint and its normalization sidecar together. If the budget is
spent and no final pair survives, start a new attempt with a fresh `run_id`.

For a previously widened root in a compatible managed run, keep the original seed
and checkpoint pair. If the pair is intact and has no verdict, the notebook
evaluates it before consulting a trunk. For an incompatible policy interface,
start a fresh run.

### Repair media and publish a bundle

Reopen the run with its original settings, including the target
behavior and `RUN_ID`. If a judged stage lacks figures or replays, fix any
renderer error and choose `MODE = "repair"`. Select **Run all** or run
the repair cell in section 6 after preparing the run. Set `RUN_ID` on the form
or supply `ADVANCED = {"run_id": "locomote_seed42"}`.

Check `provenance.json` for `"report_layout": "run/v1"`.

- **With this marker**, repair writes media under the run's `reports/`,
  refreshes the page and indexes, and leaves the bundle untouched. It works
  even on a complete bundle. There is no need to republish after repair.
- **Without it**, the stage directories hold the media. Repair requires an
  incomplete run. Publish after repair so the manifest covers the new files.

To publish an incomplete run, select `MODE = "publish"` and use **Run all**.
This also works if a session ended before the bundle write or another seed
certified later. Keep the same `RUN_ID` when switching from repair to publish.

Publication rebuilds the training summary and [result bundle](RESULT_BUNDLES.md)
from the run's records. It checks the gate and handoff recorded by the
judge and skips training and evaluation. Every stage through
the first failed verdict must have a verdict or a recorded ancestor. The
publish cell refuses a completed bundle. Choose one action at a time
and clear any overrides for a previous action.

### Train one stage manually

For debugging, choose a fresh run and set `MODE = "manual"`. In section 2,
set `TOTAL_TIMESTEPS`. Leave `STAGE_OVERRIDE` blank to train the selected
behavior, or enter a stage ID or number. This example trains only hold and
records its verdict without advancing the chain.

```python
ADVANCED = {
    "run_id": "probe_hold",
    "run_kind": "screen",
    "stage_override": "hold",
    "total_timesteps": 50_000,
}
```

To load a trusted checkpoint, set `CHECKPOINT_PATH` in section 2 to the
policy path with or without `.zip`. In section 7, set `MANUAL_VECNORM_PATH`
to its matching normalization file. Set `MANUAL_LOAD_MODE` to
`"initialize_next_stage"` for a parent handoff or `"resume_same_stage"`
for the selected stage's own checkpoint. A stage with a recorded verdict
requires a fresh attempt. Manual `recover` needs the Hold pair and
`"initialize_next_stage"`. To continue an interrupted recovery run, use
`MODE = "resume"` with its original run ID.

To continue PPO training in a fresh run, point to the numbered checkpoint
and its matching VecNormalize file in the source stage. Leave the original
stage together so the trainer can find its evaluation record and both
best-model pairs. The new run can keep the previous mean-best and
robust-best policies, each with its own statistics. A later evaluation
replaces a pair only when it improves that pair's score. The handoff still
compares those two candidates with the new final policy. See
[resume evidence](TRAINING_ARTIFACT_PRESENTATION.md#resume-evidence).

### Set the budget for a swimming run

Both swimmers use PPO. The [swimming gate](../environments/shared/motion/SWIMMING.md#certify-a-swimmer)
requires the selected policy to pass all eight held-out starts at both 2 ms and 1 ms
without physics faults. One verified passing seed unlocks the next task. For replication,
pass with a second training seed under the same settings and parent checkpoint.

One step is a 10 ms control decision. PPO updates every 5,120 steps, preserving
51.2 simulated seconds per rollout.
For a single update, set `TOTAL_TIMESTEPS = 5120` in section 2. A full Hold run
rounds up to 11,002,880 steps. At Colab's default interval of 16,384 steps,
that means 671 intermediate checkpoints. Increase `CHECKPOINT_EVERY` to save
space and spend less time evaluating checkpoints. Use `EVAL_SEEDS` to choose
checkpoint ranking starts. Keep these and `SEED` separate from the held-out panel.
Hold ranks 10-second trials at both 2 ms and 1 ms physics steps. A separate 20-second
endurance check compares the selected policy with neutral controls. The other
three behaviors use 40-second episodes.

After an interrupted certification attempt, start a fresh run. To continue from a
trusted policy in an independent screen, set `RUN_KIND = "screen"`. Only screens
accept `CHECKPOINT_PATH` or a plant override. Choose `MODE = "resume"` and set
`CHECKPOINT_PATH` to the absolute policy path with or without `.zip`.
Set `TOTAL_TIMESTEPS` to the number of **additional** steps to train.
Leave `STAGE_OVERRIDE` blank. The trainer writes to a fresh run directory and
preserves the source checkpoint. Reports count the earlier steps in
`total_decisions`.

For `recover`, the swimmer must regain station after a vertical push. In a screen,
start from scratch or set `CHECKPOINT_PATH` to a trusted Hold policy from the
same species and choose a positive training budget. The default is one
5,120-step PPO update. See the [swimming task limits](../environments/shared/motion/SWIMMING.md).

For 3D swimming, choose `follow_direction`. The target has both bearing and
elevation. Each 40-second episode requests one direction at half to full
cruise speed. Resume a screen with a 3D checkpoint. Earlier planar steering
checkpoints have incompatible commands.

```python
ADVANCED = {
    "total_timesteps": 32_768,
    "checkpoint_every": 16_384,
    "eval_seeds": "9001 8006",
    "eval_workers": 2,
    "record_forces": True,
}
```

Use distinct, nonnegative evaluation seeds, separate from the training seed.
`EVAL_WORKERS` controls parallel evaluation starts. `RECORD_FORCES` adds
water force and actuator work measurements. To evaluate a trusted checkpoint
on fresh starts, use `RUN_KIND = "screen"` and `MODE = "train"`, supply `CHECKPOINT_PATH`
and set `TOTAL_TIMESTEPS` to zero. Reserve zero for checkpoint evaluation.
Preflight and the trainer refuse a swimmer checkpoint trained on a different
plant and name the changed arrays or code. Add `"allow_plant_change": True` to
`ADVANCED` only to accept that change deliberately. A missing or malformed
fingerprint always blocks loading. See
[the plant fingerprint](../environments/shared/motion/SWIMMING.md#run-a-screen).

```python
ADVANCED = {"checkpoint_path": "/absolute/path/to/policy.zip", "total_timesteps": 0}
```

## Runtime troubleshooting

- **Checkout mismatch** — `REPO_REF` in **Set up the runtime** selects the
  Colab branch, tag or commit. Use a revision that contains the notebook
  helpers. Restart the runtime before switching revisions once imported.
- **CPU kernel restarts during setup** — For an LLVM duplicate-option error,
  select **Runtime → Restart session** and run setup first in the current
  notebook. With OSMesa, setup uses TensorBoard's built-in logging support
  without loading TensorFlow. An isolated check verifies that MuJoCo and
  SB3 can load together before training. Keep TensorFlow work in a separate
  runtime. If the check still fails, try a GPU runtime.
- **Missing media** — Check the renderer test in setup. GPU runtimes use EGL
  and CPU runtimes use OSMesa. CPU rendering can take longer. Inspect
  `reports/<stage_dir>/media_status.json` before attempting repair. Older
  runs keep this record at `<stage_dir>/media_status.json`.
- **Local Jupyter** — Install the project with the training and visualization
  extras under `constraints.txt`. Edit the settings in section 2 and
  run the notebook from the project checkout.
