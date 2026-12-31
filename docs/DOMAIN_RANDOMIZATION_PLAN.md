# Domain randomization in Mesozoic Labs

**Phases 1 and 2 support Follow Direction · Training experiments proposed · Simulation only**

[Run the expanded suite](#run-the-expanded-suite) · [Choose what to vary](#choose-what-to-vary) · [Replay a trained controller](#replay-a-trained-controller)

Start with a question the team can answer without retraining. **Which plausible changes
make a working controller fail, and how often?** Replay the same commands with one
physical change at a time. Use the answers to pick one training experiment. Keep the
current recipes and certification criteria in place through that experiment.

| Phase | Deliverable | Decision before moving on |
|---|---|---|
| 1. Build the robustness suite | A repeatable Follow Direction report for the 60 cm Triceratops robot | Can we reproduce the normal evaluation and isolate a single physical change? |
| 2. Measure sensitivity | Follow Direction diagnostics across all land models and swimmers, with matched controls and checkpoint replay | Does a realistic stress cause a repeatable loss on a capable policy? |
| 3. Test targeted training | Matched PPO runs with and without one extra source of variation | Does training recover the loss without sacrificing ordinary performance? |
| 4. Test a gradual increase | A fixed range versus the same range introduced in steps | Does scheduling improve the trade-off enough to justify the complexity? |
| 5. Roll out by model | Reviewed defaults, reporting and a rollback procedure | Which model and stage earned a change? |

Each phase can end with a decision to keep the existing defaults. Phase 4 is optional.
The decision margins in later phases are proposals for the first training study.

## 1. Build the robustness evaluation suite

### First benchmark

Use `triceratops_horridus / robot / follow_direction`. The
[0.275 m/s guide](../environments/triceratops_horridus/ROBOT_PILOT.md#the-0275-ms-walk)
passed 77 of 80 fresh simulated episodes. Its three misses were slow turns. A fall count
alone would miss them. The guide can run without a checkpoint and gives PPO a meaningful
comparison. Its results describe the controller programmed into the environment.

Start with **20 distinct reset seeds × 4 conditions = 80 episodes per controller**.
At the [25-second horizon](../configs/triceratops_horridus/robot/follow_direction.toml)
this is at most 2,000 simulated seconds or 100,000 control steps. Measure wall time on
this job before budgeting larger panels. Run the guide first. Add the selected Follow
policy and its frozen normalization statistics when a compatible pair is available.

| Condition | Single change from the reference | What to check |
|---|---|---|
| Current evaluation | Use the resolved, unmodified stage configuration | Match the existing command panel on the same seeds |
| Low traction | Pin sliding friction to **0.40** on the floor and soles | Slip, uneven steps, turns |
| Slow servo response | Fix total actuation delay at **30 ms** | Missing a restart, settling late |
| Added load | Add **1 kg** to the payload body | Drive load, saturation, speed loss |

The [normal robot evaluation](../configs/triceratops_horridus/robot/locomote.toml)
already samples friction (0.6–1.0), individual body masses, gains and force limits.
It includes observation noise, fixes delay at 10 ms and adds no payload. Preserve
those draws except for the declared change. Friction is an absolute coefficient.
The delay trial replaces 10 ms with 30 ms. The payload is at the upper end of the
training range. Label it separately from the two stresses outside that range.

### Single-seed reference check

Use the existing robot replay as a reference for the delay and payload changes.
Run this single-seed check in a full checkout with the project dependencies.
Reserve the example seed for development. The existing tool produces three
separate load trials. The suite adds scoring, friction and multiple seeds.

```bash
python -m environments.shared.scripts.robot_load_replay \
  --species triceratops_horridus --embodiment robot --stage follow_direction \
  --controller guide --seed 91000 --duration-s 25 --delay-ms 30 --payload-kg 1 \
  --out-dir scratch/robustness/load-reference
```

**Reference check on `1314c4c`.** With MuJoCo 3.10.0, all three guide trials
reached 1,250 steps. The report recorded 10 ms and 0 kg for the baseline,
10 ms and 1 kg for the payload trial, and 30 ms and 0 kg for the delay trial.
This verifies the example settings on one seed. The replay does not score Follow
success, and power estimates require measured bench calibration.

### Run the suite

From the repository root with the [base dependencies](../README.md#getting-started),
validate the development panel and then run the scripted guide. The second command
uses one process per condition. Omit `--workers 4` for sequential execution.

```bash
python -m environments.shared.scripts.robustness_report --controller guide --dry-run
python -m environments.shared.scripts.robustness_report \
  --controller guide --panel development --workers 4 \
  --out-dir scratch/robustness/triceratops-robot-follow-v1/guide
```

The default [suite](../configs/triceratops_horridus/robot/robustness_follow_v1.toml)
uses seeds 91000–91019, with 12 planned stop episodes and 18 turn episodes.
The 100 confirmation seeds 92000–92099 are reserved for the locked comparison.
For a separate exploratory study, pass `--suite` with your edited copy of the TOML.
Keep all output directories new and outside training runs. A dry run writes nothing.

For a learned controller, install the [training dependencies](../README.md#train-locally).
Set `FOLLOW_STAGE` to the trusted run's `stages/04_follow_direction` directory
with its original run structure, ancestor records and selected checkpoint pair.
Only load files you trust. The loader reads Python model archives and pickles.

```bash
python -m environments.shared.scripts.robustness_report \
  --controller checkpoint --stage-dir "$FOLLOW_STAGE" --panel development \
  --out-dir scratch/robustness/triceratops-robot-follow-v1/checkpoint
```

Use a single worker for checkpoints. Validation and scoring use the existing
[command panel](../environments/shared/command_tracking_panel.py) and
[Follow judge](../environments/shared/curriculum/command_tracking_gate.py).
The [diagnostic](../environments/shared/reporting/robustness.py) keeps baseline
evaluation active. The payload is applied after the per-body draws, before the
first forward pass, with the same mass and inertia convention as the robot replay.
The fixed guide uses the full-stride action. Zero action would give no stride.

Read `summary.md` first. Only compare controllers with the same
`protocol_sha256`, reset seeds and unaffected draws. For a failed seed, join
`episodes.csv` to `draws.jsonl` on condition and seed. The CSV lists the drive
with the highest one-second load and all drives above their provisional ratings.
Pipe characters separate multiple failure keys or drive names. A blank load can
mean the trial ended before the first full second. Ratings are simulation
references and cannot establish thermal safety. A complete directory has
`manifest.json` with checksums of the other four files.

### Make the comparison reproducible

- **Inputs.** For a policy, accept a trusted stage directory. Verify the
  [recorded handoff](../environments/shared/curriculum/checkpoints.py), file hashes,
  parent lineage, model revision, training task and matching VecNormalize file. Refuse
  a stale or missing choice instead of silently picking another checkpoint. Load with
  [the existing policy tools](../environments/shared/reporting/episode_trace.py), freeze
  normalization and use deterministic actions. Validate against the original training
  configuration before applying the separately identified diagnostic conditions.
- **Pairing.** Plan once and reuse the same reset seeds, command schedules, sensor
  noise streams and unaffected physics draws across conditions and controllers.
  Record any early termination. Require the same commands up to that point. Keep
  scenario-specific draws independent of the reset stream using
  [episode feature streams](../environments/shared/episode_start.py).
- **Separation.** Reserve distinct development and confirmation blocks. Check actual
  planned seeds against [all existing roles](../environments/shared/seed_plan.py),
  including training ranks, ranking, handoff selection, certification, publication,
  recovery references and historical pilot panels. Command planners can scan beyond
  their starting block. Check both arms before rolling. Freeze confirmation conditions
  and seeds before training. Once inspected, retire that block for future tuning.
- **Coverage.** Require at least five Follow episodes with a stop and five with a turn
  in the planned panel. Reject insufficient planned coverage before comparing outcomes.
  Keep early falls in the denominator and report actual exposure separately. Never
  replace a failed rollout with an easier seed.

### What the report must contain

| File | Contents |
|---|---|
| `manifest.json` | Schema version, `diagnostic_only=true`, repository and dependency versions, model and task identities, policy and normalization hashes or guide version, resolved suite, seed lists and protocol hash |
| `episodes.csv` | One row per controller, condition and reset. Include the requested and observed settings or a key to the full draw record, duration, termination, success, failures and stage metrics with units |
| `draws.jsonl` | Copied per-body and per-servo factors, actual friction, delay steps, payload mass change and command schedule identifiers. Retain any offset vector introduced later |
| `summary.json` and `summary.md` | Counts, paired changes with uncertainty, failure breakdown, worst condition, replay seeds, runtime and incomplete comparisons |

Report success and survival by condition. For each stress, show **lost successes**
(reference passed, stress failed) and **rescued episodes** (the reverse). The success
change in percentage points is `100 × (rescued − lost) / paired resets`. Report
95% paired bootstrap intervals by resampling complete reset pairs, with counts visible
even when all outcomes agree. The first 20 resets are a screen. Avoid conclusions from
a zero-width interval on a small panel.

**Phase 1 acceptance tests**

- [x] Reference replay agrees episode by episode with the existing evaluator on the
      same custom panel. A no-op stress has zero paired change.
- [x] Rerunning or reordering scenarios preserves draws and results on the pinned
      stack. Every stress changes the intended field, leaves unrelated draws intact
      and restores clean state after an exception.
- [x] A mismatched checkpoint pair, unsupported field, overlapping seed, nonfinite
      simulation or missing row produces an explicit error or incomplete result.
      A fall is a valid failure. No incomplete comparison can recommend a change.
- [x] The 80 guide rows reconcile with the summary. A test checkpoint exercises frozen
      normalization. Input file hashes and ordinary gate outputs are unchanged.
      The suite never writes a gate verdict, changes selection or edits a
      [sealed result bundle](RESULT_BUNDLES.md).

## 2. Measure sensitivity before changing training

### Run the expanded suite

**Follow Direction** is the common task for the nine registered land models and
the two open-water examples. Run from a checkout with the
[base dependencies](../README.md#getting-started). The first two commands
list the models and validate the development panel without writing results.
The last runs 880 simulations, including both physics timesteps for swimmers.
Use a fresh output directory for each run.

```bash
python -m examples.shared.robustness_report --list
python -m examples.shared.robustness_report --all --controller zero --dry-run
python -m examples.shared.robustness_report --all --controller zero --workers 4 \
  --out-dir scratch/robustness/controls
```

A **zero-action control** holds the neutral input. Use it to verify the simulator,
compare passive motion and check failure reporting. A model that stands still may
survive every reset and fail every moving command. Such results tell us little
about a learned walk or swim. Run each capable policy with the same conditions
before drawing conclusions about training.

Use `--all-land` for the land registry alone. Repeat `--model-id SPECIES EMBODIMENT`
to compare a subset with zero action. For a batch, `--workers` runs models
concurrently. For one fixed land controller it runs conditions concurrently.
Checkpoints and individual swimmers use one worker. The installed
`environments.shared.scripts.robustness_report` entry point also supports land
models. The combined entry point lives in `examples` because swimmers and their
assets ship in the source checkout.

### Choose what to vary

The [v2 profiles](../configs/robustness_follow_v2.toml) define one change per
condition. They apply only when you invoke the evaluator. To keep only ordinary
evaluation, pass **`--baseline-only`** (alias `--no-stress`) or set the top-level
`enabled = false` in your own copy and pass `--profiles PATH`. This preserves the
model's existing sensor noise, physics draws and delay. Training, checkpoint
selection and certification never read the diagnostic switch.

| Model | Default stresses in addition to baseline | Interpretation |
|---|---|---|
| Seven anatomical land models, bipedal and quadrupedal | `low_friction`, `heavier` | Set floor and animal contact friction to 0.40, or scale body mass and inertia by 1.10 together, preserving relative mass distribution |
| Compsognathus robot | `low_friction`, `heavier`, `slow_servo` | The delay trial uses 30 ms total. Read raw one-second RMS torque. This build has no continuous rating at the installed voltage |
| Triceratops robot | `low_friction`, `slow_servo`, `payload`, `joint_zero_small`, `joint_zero_medium`, `joint_zero_large` | Uses the original 1 kg payload and adds calibration errors bounded by 0.25°, 0.5° and 1°. Ratios use provisional continuous drive ratings |
| Nanaimoteuthis and Keuppia | `net_weight`, `hull_drag` | Double net weight in water by changing buoyancy, or multiply hull translational drag by 1.20. Keep added mass, lift and angular drag fixed |

These are exploratory sensitivity settings. The same mass multiplier across
species tests a common perturbation. It does not establish anatomical uncertainty.
To test one stress, pass `--condition NAME`. Repeat for a subset. The baseline
is automatic. Unavailable conditions fail before replay.

```bash
python -m examples.shared.robustness_report --controller guide \
  --model-id triceratops_horridus robot --condition joint_zero_medium \
  --out-dir scratch/robustness/guide-half-degree

python -m examples.shared.robustness_report --controller zero \
  --model-id compsognathus_longipes anatomical \
  --model-id compsognathus_longipes robot --baseline-only \
  --out-dir scratch/robustness/comp-controls
```

Edit a copy of the TOML to change a level or add a model override. For example,
appending this table replaces only the Velociraptor stresses with one friction
test. Use the exact names listed in the profiles. Marine overrides can also
select `arm_drag = { arms = 0.8 }` or, on the fin swimmer, `fin_drag = { fins = 1.2 }`.
The [swimmer sensitivity study](../examples/shared/SWIMMING.md#buoyancy-and-drag-sensitivity)
defines the available multipliers.

```toml
[overrides.velociraptor_mongoliensis.anatomical]
low_friction = { friction = 0.55 }
```

### Check an older run

The [training history report](TRAINING_ARTIFACT_PRESENTATION.md#domain-randomization)
shows whether the controller trained with randomization, what ranges were
configured, and how often each level occurred in the recorded episodes.
A legacy run may have settings without measurements. Rebuilding the report
leaves the archived run intact.

For the evaluation itself, check `suite.enabled` and `suite.conditions` in
each model's v2 `manifest.json`. A baseline-only run keeps ordinary variability.
Phase 1 records the conditions without an enabled flag. Match `draws.jsonl`
to `episodes.csv` by condition and seed, plus timestep for swimmers.

### Replay a trained controller

Install the [training dependencies](../README.md#train-locally). Evaluate one
trusted checkpoint at a time. Keep the complete land run with its recorded
handoff, normalization and ancestor files. For a swimmer use the trained Follow
archive for that species and the original simulation plant. Both formats can
execute code during loading. Set the paths in the shell before running.

```bash
python -m examples.shared.robustness_report --controller checkpoint \
  --model-id velociraptor_mongoliensis anatomical --stage-dir "$FOLLOW_STAGE" \
  --out-dir scratch/robustness/velociraptor

python -m examples.shared.robustness_report --controller checkpoint \
  --model-id keuppia_levante anatomical --checkpoint "$SWIM_PPO_ZIP" \
  --out-dir scratch/robustness/keuppia
```

Read `summary.md` for each model. A multi-model run links to each report and
writes its top-level `manifest.json` only after all reports finish. Keep the
per-model success rates separate. On land, each seed gets the model's own
control period, command schedule, gait criteria and tracking thresholds.
In water, a start counts once and passes only if both the 2 ms and 1 ms
integrations pass. Match marine rows by condition, seed and timestep.
Development uses seeds 91000–91019. Keep the 100 confirmation seeds for the
locked comparison. The same controller and panel should reproduce the same
measurements with the same dependencies. The report records the resolved
conditions and a protocol hash so a change of settings is visible.

### Investigate the 60 cm robot

Run the expanded conditions for a current Follow policy and the fixed guide.
The three new trials test **persistent joint-zero errors**. In the
[robot pilot](../environments/triceratops_horridus/ROBOT_PILOT.md#what-the-walk-tolerates)
the earlier gait was sensitive to miscalibration. On the current gait, the guide
passed 22 of 24 episodes with errors up to 0.25° and 19 of 24 at 1°. Repeat this on
learned controllers before choosing a training range.

The diagnostic draws one signed offset per actuated joint on its own reset stream.
It scales the same vector to each bound and holds it for the episode. Indicated
angle = physical angle − offset. The diagnostic adds the same signed offset
to the reset target and later commands before clipping. Passive joints and
contact measurements still use physical angles. Compare all joints, then isolate knees and
hip roll if needed. White sensor noise and reversal play are separate experiments.

**Guide measurements at `195f74fe`.** On MuJoCo 3.10.0 and Gymnasium 1.3.0,
the fixed guide survived all 220 simulations across two development panels.
The original four conditions reproduced all 80 Phase 1 episode records on
their common fields. To repeat the second panel in a copy of the profiles, set
the development start to 93000 and request only the three joint-zero conditions.
Keep both blocks out of future confirmation studies.

| Development seeds | Baseline | ±0.25° | ±0.5° | ±1° |
|---|---:|---:|---:|---:|
| 91000–91019 | 19/20 | 19/20 | 18/20 | 15/20 |
| 93000–93019 | 20/20 | 20/20 | 20/20 | 19/20 |

At ±1° the guide lost four successes on the first panel and one on the second.
The maximum one-second torque exceeded a provisional continuous rating on
three and one starts respectively, compared with zero at baseline. The size
of the tracking and gait effect varied by panel. Check the drives separately
and repeat with trained policies before changing any training range.

For promising effects, repeat on a second independent development panel and at least
two independently trained policies. Check video or traces for representative losses.
If both the guide and PPO miss the same restarts at normal settings, investigate
command settling and controller limits first. If the load increases without falls,
review the drive margin before calling the walk robust.

### Future work on other stages

Use the existing criteria for each stage and the model's own control rate. Keep
reward as supporting information. Report absolute performance and paired changes.

| Stage | Reuse | Report alongside survival |
|---|---|---|
| Hold | [Stance panels](../environments/shared/reporting/stance_report.py) with a matched zero-action control | Clean resets, slip, drift, support and mechanical work where available. On a six-heading task, count a reset once across headings |
| Recover | [Recovery panels](../environments/shared/recovery_evaluation.py) with the frozen calibration and matched controls | Recovery success, time to sustained stability and missed pushes. Keep the prescribed push schedule and group events by reset |
| Locomote | Command panel with its planned cruise and stand families | Cruise success, speed error, gait and slip. Report stands, displacement and falls separately |
| Follow Direction | Command panel with the stage's live schedule | Success, tracking, turns, stops, restarts, gait and slip. For robots add peak one-second RMS drive load against its provisional rating |

The first candidate for an anatomical training study is Velociraptor. Require a compatible baseline on its
current body and reward, with the [required stage sequence](../README.md#train-locally).
Keep Hold unchanged. Use the [warm-start scan](../environments/shared/scripts/warm_start_noise_scan.py)
if walking fails immediately after Recover. Check exploration and the parent policy
before attributing failure to physics. Add training-time friction support to the species constructor
only after checking the contact pairs, target geoms and
[opt-in contract](PLANT_CONTRACT.md). Test that the disabled path is unchanged.

**Decision.** Advance one model, stage and factor when the current policy clears its
ordinary stage checks and a plausible stress repeatedly costs at least **10 percentage
points** of success on the development panels. Treat a repeatable fall or overload
as a separate safety investigation even below that threshold. If nothing qualifies,
keep the suite as a regression check and spend no training budget on randomization.

## 3. Run one controlled PPO experiment

Start with the robot's Follow stage if joint-zero error qualifies. Use the evidence
from Phase 2 to set the range. A first candidate is up to **0.5°** around zero,
with **1°** reserved as an extrapolation stress. Use calibration measurements when
available. Until then, label these as sensitivity assumptions.

| Arm | Training change | Evaluation |
|---|---|---|
| A. Current recipe | Preserve every existing source of randomization | Same unmodified reference and stress suite as B |
| B. Targeted variation | Add only the selected factor, drawn once per training episode | Same reference, primary stress and secondary conditions as A |
| Fixed guide | No training | Same panels for context, excluded from the A/B estimate |

1. Use fresh [screen runs](SB3_TRAINING.md) with **three matched training seeds**
   per arm. Within a pair, start from the identical eligible Locomote checkpoint
   and statistics. Keep the budget, reward, command distribution, optimizer,
   checkpoint selection and evaluation settings fixed. Record any shared parents.
   A full [Follow budget](../configs/triceratops_horridus/robot/follow_direction.toml)
   costs 3 million steps per run, or **18 million across six runs**, excluding
   parents and evaluation. Test the wiring with short runs first.
2. Use the existing [physics randomizer](../environments/shared/episode_physics.py)
   for supported quantities. For a new factor, share the tested diagnostic transform
   with the training path. Give it its own seed stream and an explicit training-only
   switch. Preserve ordinary evaluation, including the robot's existing variability.
   Record enabled ranges and implementation versions in the
   [task fingerprint](../environments/shared/task_fingerprint.py). Start a new run
   on any change. Test for accidental inheritance into Recover or Follow.
3. Predeclare one primary stress and a minimum useful improvement. Use development
   data to size a fresh confirmation panel, starting with **100 matched resets per
   condition**. Lock the candidate, controls and analysis before opening it. For
   each training seed compute B minus A on the primary stress and on the ordinary
   reference separately. Show every seed and the equal-weight mean. Track failures
   to train or clear a stage, including runs with no eligible handoff.

**Decision.** For a candidate to merit replication, propose a mean improvement of
at least **5 percentage points** on the primary stress, gains on at least two of
three training seeds, and at most **2 points** of mean loss on the reference.
Require the ordinary gates to pass and review falls, slip, work and drive loads
against limits fixed before the trial. Reject an apparent gain from walking slower
or avoiding difficult commands.

Three training seeds provide a screen. Report uncertainty across independent training
seeds as well as paired resets. Reset counts cannot substitute for training replication.
Before adoption, repeat the locked comparison on additional independent training
seeds and fresh panels sized from the pilot. Require a positive lower 95% confidence
bound on the primary gain and a reference lower bound above −2 points, accounting
for the paired runs and shared reset seeds. If evidence remains inconclusive, retain
the previous default.

## 4. Introduce a schedule only if needed

If a useful fixed range disrupts early learning, compare it against a gradual
increase using the same parents, seeds, final range and step budget. For example,
hold the added range at zero for 20% of steps, widen it linearly through 60%, then
keep it fixed. Preserve the existing baseline variation throughout. Compare against
both A and B. Check steps to reach ordinary proficiency and final robustness.

Implement this in the training workers at episode boundaries. Derive the schedule
from saved global timesteps, log its realized values and test resume across a
boundary. Keep checkpoint evaluation fixed. The existing speed ramp in Locomote
can confound this test, so change only one schedule at a time. If the fixed range
works as well, keep the simpler recipe.

## 5. Roll out by model and keep a rollback path

| Next application | First experiment | Evidence needed |
|---|---|---|
| Triceratops and Compsognathus robots | Calibration, delay or torque limits, one at a time | Build-specific sensitivity, available sensor inputs and acceptable load margins. Add joint damping, rotor inertia or IMU bias only where measurements or failure traces justify them |
| Velociraptor, then other anatomical models | Start with friction in Locomote. Evaluate correlated mass and inertia alternatives separately | Stable current baselines and defensible anatomical ranges. Preserve mass and balance constraints for each reconstruction |
| Experimental swimmers | Evaluate learned policies with the [paired buoyancy and drag trials](#replay-a-trained-controller) | Separate aquatic measurements for depth, drift, tracking and saturation. Keep marine results outside land certification |

After single-factor evidence, reserve a few plausible combinations for a separate
interaction test. Do not train on every extreme simultaneously. Report the worst
condition by name so a strong average cannot hide a failure.

For each approved change, preserve the previous configuration and benchmark,
update only the affected model and stage, regenerate affected identity snapshots
and run the repository's ordinary certification and replication process on fresh
eligible runs. Recheck descendants after any upstream change. Keep the diagnostic
report separate from certification. Add a short per-change smoke test and run
the larger suite for candidate releases or model revisions.

**Rollback.** If ordinary gates regress, the confirmed gain disappears or drive
loads exceed the agreed limit, restore the previous recipe and use only checkpoints
compatible with that recipe and model revision. Archive both reports and the
failing seeds. Never resume across a changed task identity.
