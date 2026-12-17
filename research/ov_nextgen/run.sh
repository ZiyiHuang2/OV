#!/usr/bin/env bash
# Invoke from the repository root. All extra arguments are forwarded to train.py.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${SOURCE_MANIFEST:?source manifest path}" "${SOURCE_NAME:?original source name}"
: "${DINOV3_REPO:?DINOv3 checkout}" "${BACKBONE:?backbone weight}" "${HEAD:?DINO.txt head}" "${BPE:?tokenizer}"
: "${BACKBONE_SHA256:?verified hash}" "${HEAD_SHA256:?verified hash}" "${BPE_SHA256:?verified hash}"
python "$here/audit.py" >&2
exec python "$here/train.py" "$@" --source-manifest "$SOURCE_MANIFEST" --source-name "$SOURCE_NAME" \
  --dinov3-repo "$DINOV3_REPO" --backbone "$BACKBONE" --head "$HEAD" --bpe "$BPE" \
  --backbone-sha256 "$BACKBONE_SHA256" --head-sha256 "$HEAD_SHA256" --bpe-sha256 "$BPE_SHA256"
