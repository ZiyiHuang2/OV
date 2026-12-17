#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OV_ROOT="$PWD"
sha256sum -c OV_TS_SHA256SUMS
python research/ov_ts/audit.py
for suite in research/ov_nextgen research/ov_pilot research/ov_ts ov_strategy; do
  (cd "$suite" && python -m unittest discover)
done
