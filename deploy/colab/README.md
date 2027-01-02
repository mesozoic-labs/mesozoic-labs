# Run the SB3 notebook from a terminal

Use this launcher for Google Colab sessions paid for with existing compute
units. It never buys units or configures billing. For Google Cloud Batch,
see [deploy/batch](../batch/README.md). The [interactive notebook](../../docs/SB3_TRAINING.md)
still works independently.

## Start with an offline preview

Run from a Git checkout on Linux or macOS. The launcher reads the committed
[SB3 notebook](../../notebooks/sb3_training.ipynb) and passes the full commit
ID to its setup cell. For live use, choose a commit available in the upstream
GitHub repository. Commit or set aside any notebook edits first. Use the same
checkout revision to launch a campaign. For recovery, the host reads the
notebook from the original commit in local Git even after a launcher upgrade.

```sh
python3.12 -m venv ~/.venvs/mesozoic-colab
. ~/.venvs/mesozoic-colab/bin/activate
python -m deploy.colab.launch --campaign trial --species velociraptor_mongoliensis \
    --seeds 42 --run-kind quick_test
```

The preview validates the form and compiles all code cells without credentials,
a runtime, or a queue write. A curriculum quick test requests 50,000 steps per stage.
For a short independent swimmer run use `--run-kind screen --total-timesteps 5120`.
For Stegosaurus and Quetzalcoatlus the launcher selects the model's own behavior
when omitted. These PPO screens save the final policy and observation statistics
under `logs/<species>/anatomical/ppo_screen/<timestamp>/`. They have no periodic
checkpoints. Start a fresh campaign after an interruption.

```sh
python -m deploy.colab.launch --species stegosaurus_stenops --seeds 42 --behavior locomote --total-timesteps 168
python -m deploy.colab.launch --species quetzalcoatlus_northropi --seeds 42 --behavior glide --total-timesteps 800
```

## Train a swimmer

Keuppia and Nanaimoteuthis use `--run-kind certify` by default. Train one
behavior at a time in order, `hold` → `recover` → `locomote` → `follow_direction`.
The launcher uses the campaign run ID under
`MyDrive/mesozoic-labs/logs/<species>/anatomical/ppo/`. Check
`certification.json` for a passing verdict before the next submission.
A verified receipt confirms the saved report even when the gate failed.

```sh
python -m deploy.colab.launch --campaign reef --species keuppia_levante --seeds 42 --behavior hold
python -m deploy.colab.launch --campaign reef --species keuppia_levante --seeds 42 --behavior recover \
    --trunk-from reef-keuppia_levante-anatomical-hold-s42
```

Use `--trunk-from auto` (default) to find a certified parent on Drive.
To run independently without a prerequisite, choose `--run-kind screen`.
Screens stay in `ppo_screen/` and cannot unlock another behavior.

## Train a glider

To train a specific *Quetzalcoatlus northropi* behavior, name the species
and behavior explicitly. The launcher runs the same
[SB3 notebook](../../notebooks/sb3_training.ipynb) as interactive Colab.
Omitting the behavior keeps the original `glide` screen.

```sh
python -m deploy.colab.launch --campaign glide --species quetzalcoatlus_northropi \
    --behavior hold --seeds 0 --total-timesteps 800 --hardware CPU
```

Choose `hold` for a steady descent, `recover` for a roll disturbance,
`locomote` for speed tracking or `follow_direction` for a turn. These four
experimental PPO tasks can each start from scratch. Aerial pilots default
to one rollout of 800 decisions on CPU. Longer runs take positive multiples
of 800. Follow [Connect and submit](#connect-and-submit) and add `--submit`
to allocate a runtime.

For these four behaviors, the launcher uses the campaign run ID as the
folder name. After verification and release, inspect `evaluation.json` under
`MyDrive/mesozoic-labs/logs/quetzalcoatlus_northropi/anatomical/ppo_screen/<run_id>/`.
It compares the policy with the scripted glide. The same folder holds
`run.json`, `policy.zip` and `observation.pkl`. Start a new campaign after
an interruption. The runner saves only the final policy.

To reuse a trusted policy and its observation statistics, give
`--trunk-from` the completed run ID of the previous behavior in the order
above. After the Hold run has synced, preview a Recover pilot with

```sh
python -m deploy.colab.launch --campaign glide --species quetzalcoatlus_northropi \
    --behavior recover --seeds 0 --trunk-from glide-quetzalcoatlus_northropi-anatomical-hold-s0
```

## Connect and submit

Install the optional CLI in this environment only. Use Google's
[Colab CLI](https://github.com/googlecolab/google-colab-cli) sign-in flow in a
private terminal. Check that the account and balance are the intended ones.

```sh
python -m pip install -r deploy/colab/requirements.txt
colab --auth oauth2 usage
python -m deploy.colab.launch --campaign trial --species velociraptor_mongoliensis \
    --seeds 42 --run-kind quick_test --hardware CPU_HIGH --max-sessions 1 --submit
```

If you already authenticate the CLI through application default credentials,
use `--auth adc` for **every** command, including status and resume. Keep the
same account and CLI session store throughout. Drive access is separate.
Review Google's Drive consent in the browser for each new runtime and press
Enter in the terminal when prompted. The mount grants that runtime read/write
access to Drive. Do not share prompt URLs, paste secrets in chat, redirect
the consent terminal into logs, or commit credentials.

A submission sends one Python request containing the actual code cells in
notebook order. This avoids waiting on a local connection between cells.
The notebook installs its own dependencies, runs preflight, the baseline,
training and checkpoint selection, and applies the usual behavior gates.
The final cells run evaluation, plots, replays, verification, Drive flush
and automatic disconnect. The terminal prints paths for saved media. A
failed gate can save evidence and disconnect early. Unexpected errors can
leave an allocated runtime for inspection.

## Queue a campaign

```sh
python -m deploy.colab.launch --campaign raptor --species velociraptor_mongoliensis \
    --behavior hold --seeds 42 43 44 --hardware L4 T4 CPU_HIGH --min-units 20 --submit
python -m deploy.colab.status
```

For curriculum models, train `hold`, `recover`, `locomote` and `follow_direction` in
successive campaigns. Confirm the preceding run passed and synced its artifacts
before scheduling the next behavior. The notebook checks the full chain.
Add `--no-replay-dashboard` or set `replay_dashboard = false` in a TOML
manifest to save clean camera videos only. The default also saves a
[dashboard](../../docs/SB3_TRAINING.md#choose-clean-videos-or-dashboards).

`--species all` selects models supporting the requested behavior and embodiment.
It defaults to Hold and includes Quetzalcoatlus only for `--behavior glide`.
The [sample manifest](hold.toml) requests full Hold budgets
for all nine eligible anatomical models and three seeds each. Review all 27 jobs before adding
`--submit`. A TOML manifest accepts the notebook options in `launch --help`
using underscores and arrays for species and seeds. Runtime limits and
submission are always explicit command-line choices.

```sh
python -m deploy.colab.launch --manifest deploy/colab/hold.toml
# Use an attended terminal for each Drive grant.
python -m deploy.colab.launch --manifest deploy/colab/hold.toml --submit --watch
```

* A pass fills open slots one at a time. Repeating the same command skips
  previously submitted attempts, including failed and interrupted ones.
  `--watch` rechecks hourly while jobs remain queued. It exits when all are
  submitted. Ctrl-C stops the launcher without stopping submitted notebooks.
  Use one launcher host per account. A local file lock serializes operations
  for one state directory and cannot lock out a separate browser or host.
* `--max-sessions` defaults to three and can be lowered. Every live assignment
  counts, including unnamed sessions. The launcher requests at most one
  accelerator across the account. It tries L4, T4 and high-memory CPU in
  order. Use `--hardware L4 T4` for GPU only, or add `CPU` for standard RAM.
  Only an explicit refusal and unchanged live inventory allow fallback.
* `--min-units` blocks new work at or below the requested balance. This is a
  launch threshold. Already running sessions can consume the reserve.
* Run IDs include campaign, species, embodiment, behavior and seed. Give
  independent runs distinct campaign names. A changed revision or
  conflicting settings under an existing ID stop submission.

## Check results and recover

The default journal lives outside Git in
`~/.local/state/mesozoic-labs/colab/`. Keep it private and backed up.
Use the same `--state-dir` across commands. It holds settings, a record of
each allocation and submission, generated scripts and local notebook logs.
A lost client can leave those logs incomplete.

```sh
python -m deploy.colab.status
python -m deploy.colab.status --offline
python -m deploy.colab.status --drive-root "/path/to/My Drive"
python -m deploy.colab.status --watch 300 --stale-after 1800
```

Live status compares Colab assignments with billing and reads small
status and progress files on owned runtimes. It never executes code on a training
kernel. For a locally available Drive copy, `--drive-root` also reads
`mesozoic-labs/colab-runs/<run_id>/<attempt>.json`. These receipts stay outside
the [training artifacts](../../docs/DRIVE_LAYOUT.md). Offline snapshots alone
cannot confirm release.

| Status | Interpretation |
| --- | --- |
| `queued` | No notebook has been submitted. |
| `active` or `finishing` | Check the event and UTC timestamp. Allow time for evaluation, reports and flush. |
| `verified_and_released` | Notebook verification was observed and the assignment is gone. Inspect the gate verdict or saved evaluation separately for policy quality. |
| `failed` | Inspect the attempt log, Drive artifacts and live assignment. Save any unsynced work before manually releasing a failed, idle runtime. |
| `review_interruption` | The last observation was during training and the assignment is gone. Check Drive before resuming. |
| `released_unverified` or `check_*` | Reconcile the CLI, journal and Drive. Never infer success or retry from a missing marker or timeout. |

If allocation was interrupted **before** submission, `check_allocation`
includes the pending session name. Check the signed-in account, sessions
and Drive first. Only after confirming the reservation is absent and
unsubmitted, clear that reservation with
`python -m deploy.colab.reconcile --run-id RUN_ID --absent-session NAME`.
This command refuses a live or unrecognized runtime and leaves submitted
attempts intact. It does not launch a job.

### Monitor a submitted notebook

The watch example prints one JSON record every five minutes until none of
the selected runs have a live assignment. Use `--run-id` to narrow the
selection. The minimum watch interval is 30 seconds. Closing the watcher
leaves the detached CLI and the notebook alone.

* **Client connection.** A detached supervisor records its child's status
  every 30 seconds in a private `.log.client` file. A heartbeat older than
  two minutes is stale. An exit code describes the local CLI process.
  Check the assignment and remote progress separately. A running process
  cannot prove a healthy connection. A dead client can leave a working VM.
* **Checkpoint progress.** Compare `training.steps` and
  `training.checkpoint_step`. A local `.health` file tracks when each
  counter advanced for this stage and attempt. Unchanged counters can flag
  separate warnings after 30 minutes by default. Set `--stale-after` in
  seconds above the normal save and evaluation interval. With a synced
  Drive, the monitor also checks that expected files exist and have data.
* **Responding to warnings.** Inspect `issues`, the notebook event and Drive
  before acting. Allow for slow evaluations and delayed sync. A warning
  never triggers a stop, retry or new allocation. If the host sleeps,
  observations pause and the remote assignment may still progress.

### Recover an interrupted run

Inspect the released PPO run's latest attempt number and newest checkpoint
files. Preview the continuation before adding `--submit`. Replace `4200000`
with the reviewed step from the matching model and VecNormalize filenames.

```sh
python -m deploy.colab.resume --run-id raptor-velociraptor_mongoliensis-anatomical-hold-s42 \
    --stage hold --checkpoint-step 4200000
python -m deploy.colab.resume --run-id raptor-velociraptor_mongoliensis-anatomical-hold-s42 \
    --stage hold --checkpoint-step 4200000 --after-attempt 1 --hardware L4 T4 --submit
```

If the local client stopped recording before training, provide the synced
Drive evidence with `--drive-root` on the resume command too.
The reviewed attempt number prevents a repeated command from submitting the
next retry. Keep a copy of the original files before continuing. Use trusted
checkpoints only because loading VecNormalize deserializes Python objects.
Curriculum PPO requires `--checkpoint-step` on submission. On the new runtime,
the launcher checks the reviewed pair, training counters, plant identity,
seed and original budget. A newer save, orphan, damaged pair or changed
selection stops recovery for review. The trainer resumes the same stage in
place for the remaining steps. Confirm a fresh observation beyond the
reviewed step before counting new progress.
For swimmer screens use `--checkpoint checkpoints/hold-20480.zip` in place of
`--stage` and `--checkpoint-step` with the latest saved relative path. A continuation writes
to a fresh timestamped folder with the remaining budget. The launcher only
continues runs recorded by this queue and its matching Drive receipts. It
never adopts other notebooks or retries a failed gate. For interrupted swimmer
certification, start a fresh campaign.

## Agent and operator checks

1. Preview and confirm scope, account, balance, concurrency and authorization.
   Never run `--submit` as a test. Leave unrelated runtimes and other queues alone.
2. Check status before acting. A pending Drive grant belongs only to its
   requesting session. Stop for sign-in, changed accounts, or new permissions.
3. On ambiguous startup, preserve the journal and inspect live sessions.
   Never clear a submission record, use unqualified stop commands or run
   diagnostic cells on a busy kernel.
4. Verify final reports in Drive before counting a result. Follow the
   [training guide](../../docs/SB3_TRAINING.md) for gate and checkpoint semantics.

Run the offline suite with `python -m pytest deploy/colab/tests`. Tests use
temporary directories and fake clients. No Google login or Colab units are required.
