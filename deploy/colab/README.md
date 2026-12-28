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
checkout revision throughout a campaign.

```sh
python3.12 -m venv ~/.venvs/mesozoic-colab
. ~/.venvs/mesozoic-colab/bin/activate
python -m deploy.colab.launch --campaign trial --species velociraptor_mongoliensis \
    --seeds 42 --run-kind quick_test
```

The preview validates the form and compiles all code cells without credentials,
a runtime, or a queue write. A land quick test requests 50,000 steps per stage.
For a short swimmer run use `--total-timesteps 5120` with the default run kind.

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
* Run IDs include campaign, species, embodiment, behavior and seed. Give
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
```

Live status compares Colab assignments with billing and reads only a
small JSON file on each owned runtime. It never executes code on a training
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

To continue a released PPO run, inspect the latest attempt number and its
checkpoint files. Preview the continuation before adding `--submit`.

```sh
python -m deploy.colab.resume --run-id raptor-velociraptor_mongoliensis-anatomical-hold-s42 --stage hold
python -m deploy.colab.resume --run-id raptor-velociraptor_mongoliensis-anatomical-hold-s42 \
    --stage hold --after-attempt 1 --hardware L4 T4 --submit
```

If the local client stopped recording before training, provide the synced
Drive evidence with `--drive-root` on the resume command too.
The reviewed attempt number prevents a repeated command from submitting the
next retry. Keep a copy of the original files before continuing. Land PPO
resumes the same stage in place from the newest intact policy and normalization
pair. The trainer checks the original recipe and computes the remaining budget.
For swimmers use `--checkpoint checkpoints/hold-20480.zip` in place of
`--stage`, substituting the latest saved relative path. A continuation writes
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
