# Run training notebooks from a terminal

Use this launcher for Google Colab sessions paid for with existing compute
units. It never buys units or configures billing. For Google Cloud Batch,
see [deploy/batch](../batch/README.md). The [interactive notebook](../../docs/SB3_TRAINING.md)
still works independently.

## Start with an offline preview

Run from a Git checkout on Linux or macOS. The launcher reads the committed
[SB3 notebook](../../notebooks/sb3_training.ipynb) for land and marine models
or the [aerial notebook](../../notebooks/aerial_training.ipynb) for gliders.
It passes the full commit ID to the setup cell. For live use, choose a commit available in the upstream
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
a runtime, or a queue write. A land quick test requests 50,000 steps per stage.
For a short swimmer run use `--total-timesteps 5120` with the default run kind.

## Train a glider

Preview an experimental *Quetzalcoatlus northropi* pilot. The launcher uses a CPU
by default for aerial PPO. The following command requests one rollout of 800
decisions. Follow [Connect and submit](#connect-and-submit) and add `--submit`
when ready to allocate the runtime.

```sh
python -m deploy.colab.launch --campaign glide --species quetzalcoatlus_northropi \
    --behavior hold --seeds 0 --total-timesteps 800 --hardware CPU
```

Each behavior can train from scratch. Choose `hold` for a steady descending
glide, `recover` for a roll disturbance, `locomote` for speed tracking or
`follow_direction` for a turn. Set `--total-timesteps` to a positive multiple
of 800. Use a separate campaign for aerial species. The existing `--species all`
selection covers land and marine models. Aerial pilots have no certification,
embodiment selection or periodic checkpoints.

The notebook saves `run.json`, `evaluation.json`, `policy.zip` and
`observation.pkl` under `MyDrive/mesozoic-labs/logs/aerial/<run_id>/`. Check
`python -m deploy.colab.status` for the current phase and inspect the policy
and scripted results in `evaluation.json` after verification and release.
An interrupted pilot needs a fresh campaign name.

To transfer weights and observation statistics from a completed run, give
`--trunk-from` the trusted run ID of the preceding behavior in the order above.
The runner checks the saved model and behavior before training. For example,
after the Hold run above has synced, preview a Recover pilot with

```sh
python -m deploy.colab.launch --campaign glide --species quetzalcoatlus_northropi \
    --behavior recover --seeds 0 --trunk-from glide-quetzalcoatlus_northropi-hold-s0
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
The land notebook installs its own dependencies, runs preflight, the baseline,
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

For land models, train `hold`, `recover`, `locomote` and `follow_direction` in
successive campaigns. Confirm the preceding run passed and synced its artifacts
before scheduling the next behavior. The notebook checks the full chain.
Add `--no-replay-dashboard` or set `replay_dashboard = false` in a TOML
manifest to save clean camera videos only. The default also saves a
[dashboard](../../docs/SB3_TRAINING.md#choose-clean-videos-or-dashboards).

The [sample manifest](hold.toml) requests full Hold budgets for all nine
anatomical species and three seeds each. Review all 27 jobs before adding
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
* Run IDs include campaign, species, behavior, seed and, outside aerial pilots, embodiment. Give
  independent experiments distinct campaign names. A changed revision or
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
| `verified_and_released` | Notebook verification was observed and the assignment is gone. Inspect the gate verdict or swimmer summary separately for policy quality. |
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
Land PPO requires `--checkpoint-step` on submission. On the new runtime,
the launcher checks the reviewed pair, training counters, plant identity,
seed and original budget. A newer save, orphan, damaged pair or changed
selection stops recovery for review. The trainer resumes the same stage in
place for the remaining steps. Confirm a fresh observation beyond the
reviewed step before counting new progress.
For swimmers use `--checkpoint checkpoints/hold-20480.zip` in place of
`--stage` and `--checkpoint-step` with the latest saved relative path. A continuation writes
to a fresh timestamped folder with the remaining budget. The launcher only
continues runs recorded by this queue and its matching Drive receipts. It
never adopts other notebooks or retries a failed gate.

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
