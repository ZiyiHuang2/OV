#!/usr/bin/env bash
# Run only short source training. Never proceed to a formal run automatically.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="${1:?usage: bash kd_preflight.sh NEW_DIRECTORY K1|K2|K3 [reviewed.json] [parent-K2.json]}"
arm="${2:?arm required}"
case "$arm" in
  K1) [[ $# == 2 ]] || exit 2; vocab=() ;;
  K2) [[ $# == 3 ]] || exit 2; vocab=(--vocab "$3") ;;
  K3) [[ $# == 4 ]] || exit 2; vocab=(--vocab "$3" --parent-vocab "$4") ;;
  *) echo 'Expected K1, K2 or K3' >&2; exit 2 ;;
esac
steps="${STEPS:-400}"
[[ "$steps" =~ ^[1-9][0-9]{2}$ && "$steps" -ge 300 && "$steps" -le 500 ]] || exit 2
if [[ -e "$dest" ]]; then echo "Use a new directory: $dest" >&2; exit 2; fi
for weight in 1 5 10; do
  bash "$here/run.sh" train --arm "$arm" "${vocab[@]}" --kd "$weight" \
    --max-steps "$steps" --probe-every 25 --output "$dest/kd$weight"
done
python "$here/preflight.py" --after-step 50 "$dest"/kd{1,5,10} > "$dest/summary.json"
