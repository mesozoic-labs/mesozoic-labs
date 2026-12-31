# Share a certified land policy on Hugging Face

Use one model repository per species, embodiment and algorithm. Publish several
training seeds for a behavior together. Choose one as the default checkpoint and
keep the others available for evaluation and continued training. Anyone with read
access to that revision can reuse it without the publisher's Drive or GCP account.

For a team using Google Cloud Batch, start with [GitHub Actions](#publish-with-github-actions).
You can also [publish local runs](#publish-from-local-or-mounted-storage) or
[publish from Cloud Storage](#publish-from-google-cloud-storage) with the CLI.

## Publish with GitHub Actions

The [reusable publisher](../.github/workflows/publish-huggingface.yml) runs
inside a private operations repository on GitHub.com. Its manual workflow
dispatches from `main`. This keeps the run IDs, logs and credentials there.
Training and automatic curriculum progression never trigger an upload.

1. In the private repository, open **Actions → Meso Hub → Run workflow**.
   Select a land species and the exact certified behavior. Batch stores
   anatomical PPO runs. Use the local CLI for robot or SAC models.
2. Enter the published **run IDs** of all passing training seeds for that
   behavior, separated by commas. For example, use `hold-s42,hold-s60,hold-s80`
   and set **default_seed** to `60` if you want that policy loaded by default.
   Leave it blank to use the first run. Use actual run IDs from your inventory.
3. Choose **preview** and leave **approval** empty. Visibility defaults to
   **private**. The preview reads GCS, verifies the parents, task, gate and
   recipe, and packages the selected seeds without contacting Hugging Face.
   Check the repository name, seed list, default, visibility and archive size
   on the run summary. A provisional group gets no approval code. The
   behavior's configuration determines how many distinct passing seeds it needs.
4. Review the [contents of the sealed archives](#publish-from-local-or-mounted-storage)
   including all parents. Start a new dispatch with the same selection, choose
   **publish** and paste the approval code. The workflow rebuilds the package
   and checks the code before writing. Changes to the evidence, release choices,
   caller commit or publisher commit require a new preview.
5. Save the full **Hub commit SHA** from the summary to [load a specific
   policy](#select-a-seed-and-train-the-next-behavior). The selected behavior's
   release replaces its previous default group in a single Hub commit. Include
   all seeds that should count together each time. Older commits remain usable.

Each dispatch downloads the runs and stages uncompressed archives on a temporary
runner. Allow space for both copies and account for GCS egress. Large releases
can use the CLI on a machine with more disk. No GitHub artifact is created.

### Connect a private caller

Pin the reusable workflow to a reviewed 40-character commit in the caller's
`jobs.release.uses`. The public workflow has only a `workflow_call` trigger.
The caller supplies `contents: read` and `id-token: write`, forwards the
seven form fields by name, and passes only the `HF_TOKEN` secret on publish.
Use the [workflow definition](../.github/workflows/publish-huggingface.yml)
for the field types. Protect the caller's `main` branch and restrict write
access to trusted publishers. The approval code checks that the selection
matches the preview. It does not enforce independent review.

| Private caller setting | Value |
| --- | --- |
| Actions variable `MESO_PROJECT` | Training project ID |
| Actions variable `MESO_BUCKET` | Private bucket name without `gs://` |
| Actions variable `MESO_HUB_PROVIDER` | Full provider path starting with `projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/` |
| Actions secret `HF_TOKEN` | [Fine-grained token](https://huggingface.co/docs/hub/security-tokens) with read and write access to the destination model |

Use [direct Workload Identity Federation](https://github.com/google-github-actions/auth#direct-workload-identity-federation).
Restrict the Google provider to the private caller's numeric repository and owner
IDs, private visibility, manual event, main branch, exact caller workflow and
SHA-pinned reusable workflow. Grant its principal `roles/storage.objectViewer`
on both managed folders `mesozoic-labs/logs/` and `mesozoic-labs/imports/`.
The verifier checks both for ambiguous IDs and imported parents. No service
account key, storage writes or Batch submission permissions are required.

Preview works before setting a Hub secret. For a narrowly scoped token, create
the model repository shown in the preview with the intended visibility first.
The publisher can also create it when the token has that permission. It refuses
to change an existing repository's visibility.

## Publish from local or mounted storage

From a checkout compatible with the training run, install the optional Hub client
and training dependencies. Authenticate with the Hugging Face CLI or a scoped
`HF_TOKEN` in the operator's environment. Keep credentials out of logs and notebooks.

```sh
python -m pip install -c constraints.txt -e ".[train,viz,hub]"
hf auth login
```

For example, set `TREE` to the folder containing the original run directories.
Replace the example run IDs with actual IDs. This command builds and checks the
release locally, prints the destination and seed selection, and makes no Hub request.

```sh
TREE=logs/triceratops_horridus/robot/ppo
python -m environments.shared.hub publish "$TREE/hold-s50" "$TREE/hold-s54" "$TREE/hold-s58"
```

The **first run** selects the default policy. Supply one run to publish one seed.
Supply all the compatible seeds you want to count together in a single command.
Each must have its own training seed and run ID. Evaluation episodes and retries
of the same seed do not count as independent training runs. A group must match
the same model, behavior, algorithm, plant, task, gate and training recipe.
Recover also checks the measured recovery profile.

Review all files listed in each `publication/artifact_manifest.json` before uploading.
**This shares the entire sealed evidence for each run and its required parents.**
That can include intermediate checkpoints, TensorBoard events, local paths and
hardware details. The derived top-level `reports/` directory is excluded. Each run
must fit in an 8 GiB ZIP, including its manifest. Allow space for the staged
archives and the Hub cache. Keep the original bundles intact.

Add `--upload` to commit the release. The default repository for this example is
`mesozoic-labs/triceratops-horridus-robot-ppo`. Use `--repo-id owner/name` to
choose your own repository on both publish and load. The destination defaults
to private. Add `--public` for a public repository. An existing repository with
different visibility is refused. Existing top-level model cards are preserved.

```sh
python -m environments.shared.hub publish "$TREE/hold-s50" "$TREE/hold-s54" "$TREE/hold-s58" --upload
```

Save the printed **Hub commit SHA** alongside the experiment. This identifies
the weights and evidence. The training revision inside each seed record identifies
the code. Use the original training checkout and recorded dependencies when
reproducing an experiment. A newer incompatible simulator or task will refuse it.

## Publish from Google Cloud Storage

Use the [Batch operator setup](../deploy/batch/README.md#cloud-storage), including
`GCS_BUCKET`, Application Default Credentials with read and list access, and
`python -m pip install -r deploy/batch/requirements.txt -c constraints.txt`.
For Batch's anatomical PPO runs, pass the species and published **run IDs**.
The preview downloads the requested runs and their ancestors to temporary storage.

```sh
python -m deploy.batch.hub velociraptor_mongoliensis "$RUN_42" "$RUN_60" "$RUN_80"
```

Use the same `--upload`, `--public` and `--repo-id` options after review.
The operator handles Hub credentials. Neither training workers nor the
[automatic Batch progression](../deploy/batch/README.md#advance-after-each-certified-behavior)
need access to Hugging Face.

## Select a seed and train the next behavior

Set `REVISION` to the full 40-character Hub commit SHA from a trusted publisher.
**SB3 and VecNormalize files can execute code when loaded.** Check the source
and revision before using `--trust-repo`. Checksums establish file integrity. They
cannot make an untrusted publisher safe.

```sh
python -m environments.shared.hub load \
  --species triceratops_horridus --embodiment robot --algorithm ppo \
  --behavior hold --seed 54 --revision "$REVISION" --trust-repo \
  --output-dir ./imported-logs
```

Omit `--seed` for the publisher's default. Only that seed's archives and its
ancestors are downloaded. The output directory must be new. After validation,
the command prints the policy, matching VecNormalize file and absolute training
parent path. Set `HOLD_DIR` to that printed parent to train a **new** run.

```sh
python -m environments.shared.train --species triceratops_horridus --embodiment robot \
  run --behavior recover --algorithm ppo --trunk-from "$HOLD_DIR"
```

Keep the imported siblings together. The trainer checks their lineage again.
For an anatomical PPO release, [import the verified runs into Batch](../deploy/batch/README.md#use-a-colab-run-as-a-prerequisite)
using the restored log tree and each original run ID.

## Run inference in Python

```python
import os
from environments.shared.hub import load_pretrained
from environments.shared.model_id import ModelId

model, env = load_pretrained(
    ModelId("triceratops_horridus", "robot"),
    behavior="hold",
    seed=54,
    revision=os.environ["REVISION"],
    trust_repo=True,
)
try:
    obs = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    obs, rewards, dones, info = env.step(action)
finally:
    env.close()
```

The returned vector environment applies frozen observation normalization and
returns raw rewards. For a persistent copy use `download_model` with the same
arguments and `output_dir=Path("imported-logs")`. Call `.load()` on the result for
inference. The Python publisher is `publish_model(run_dir, replicates=[second, third])`,
where each path is a `pathlib.Path`. Like the CLI with `--upload`, it writes to the Hub.

## How to read a release

- `hold/release.json` names the default training seed, the runs included in this
  publication, their combined status and the current stage's required seed count.
  The model card in `hold/README.md` links to each seed.
- `hold/seeds/54.json` pins that seed's selected pair, training revision, task and
  gate hashes, and the ordered archive hashes. Each original run retains the
  replication count it saw at training time.
- `runs/<sha256>.zip` contains a verified result bundle. Shared ancestors are
  included once. The other behavior folders use the same layout.

Each publication updates that behavior's default group in one commit. An earlier
seed omitted from a later group remains available by seed. Republishing the same
seed updates its file, and the earlier Hub revision still identifies the original.

Each source must be a complete, current-layout [managed certification run](RESULT_BUNDLES.md)
with a passing target and complete compatible ancestors. Screens, quick tests,
partial runs, failed gates and marine experiments are ineligible. Every seed must
pass individually. The release is provisional below the configured
`certification_seeds` threshold, certified for a single seed that meets it, and
replicated when at least two seeds meet it. A passing seed can start the next
behavior while replication is pending.
