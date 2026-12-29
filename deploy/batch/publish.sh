#!/usr/bin/env bash
# Capture stdout as IMAGE_DIGEST. Authenticate Docker with Artifact Registry first.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PROJECT_ID:?Set PROJECT_ID to the destination project}"
region=${REGION:-us-central1}
if [[ ! $region =~ ^[a-z][a-z0-9-]*[0-9]$ || ! $PROJECT_ID =~ ^[a-z][a-z0-9-]*[a-z0-9]$ ]]; then
    echo "Invalid REGION or PROJECT_ID" >&2
    exit 1
fi
if [[ -n ${BATCH_RELEASE_FILE:-} && -e $BATCH_RELEASE_FILE ]]; then
    echo "Use a fresh release receipt path." >&2
    exit 1
fi
revision=$(git rev-parse HEAD)
verify_main() {
    local remote
    remote=$(git ls-remote --exit-code https://github.com/mesozoic-labs/mesozoic-labs.git refs/heads/main)
    if [[ ${remote%%[[:space:]]*} != "$revision" || $(git rev-parse HEAD) != "$revision" ]]; then
        echo "Publication requires the current official main revision." >&2
        exit 1
    fi
}
verify_main
image="$region-docker.pkg.dev/$PROJECT_ID/meso-train/trainer:$revision"
deploy/batch/build.sh --platform linux/amd64 --load -t "$image" >&2
deploy/batch/smoke.sh "$image" >&2

verify_main
# Read the manifest digest returned by this push, even if another publisher retags the image.
digest=$(docker push "$image" | awk -v tag="$revision:" '
    { print >> "/dev/stderr" }
    $1 == tag && $2 == "digest:" { print $3 }
')
if [[ ! $digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "Docker did not report one manifest digest" >&2
    exit 1
fi
if [[ -n ${BATCH_RELEASE_FILE:-} ]]; then
    (umask 077; set -o noclobber
     printf '{"revision":"%s","image_digest":"%s"}\n' "$revision" "$digest" > "$BATCH_RELEASE_FILE")
fi
printf '%s\n' "$digest"
