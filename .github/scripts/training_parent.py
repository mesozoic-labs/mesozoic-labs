"""Authorize an earlier training artifact before GitHub Actions restores executable policies."""

import json
import os
import re
import subprocess
from pathlib import Path


def _api(path: str) -> dict:
    data = json.loads(subprocess.check_output(["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]))
    if not isinstance(data, dict):
        raise ValueError("Expected a GitHub Actions response object.")
    return data


def training_artifact(run_id: str) -> str:
    if not re.fullmatch("[1-9][0-9]{0,19}", run_id):
        raise ValueError("Expected a previous Actions run ID.")
    run = _api(f"actions/runs/{run_id}")
    repository = os.environ["GITHUB_REPOSITORY"]
    attempt = run.get("run_attempt")
    sha = run.get("head_sha", "")
    if (
        run.get("id") != int(run_id)
        or run.get("repository", {}).get("full_name") != repository
        or run.get("head_repository", {}).get("full_name") != repository
        or run.get("path") != ".github/workflows/train.yml"
        or run.get("event") != "workflow_dispatch"
        or run.get("head_branch") != "main"
        or run.get("status") != "completed"
        or run.get("conclusion") != "success"
        or type(attempt) is not int
        or attempt < 1
        or not re.fullmatch("[0-9a-f]{40}", sha)
    ):
        raise ValueError("Choose a successful Train a model dispatch from this repository's main branch.")
    # A same-named tag must not vouch for code outside the main branch's history.
    main = _api("git/ref/heads/main")["object"]["sha"]
    if sha != main and _api(f"compare/{sha}...{main}")["status"] != "ahead":
        raise ValueError("The parent training commit is outside main's history.")
    return f"training-{run_id}-{attempt}"


if __name__ == "__main__":
    artifact = training_artifact(os.environ["PARENT_RUN"])
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as outputs:
        print(f"artifact={artifact}", file=outputs)
