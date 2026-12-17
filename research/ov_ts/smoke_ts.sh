#!/usr/bin/env bash
set -euo pipefail
root=${1:?new output directory}
micro=${2:-2}
[[ "$micro" =~ ^(1|2|4)$ ]]
mkdir -p "$(dirname "$root")"
mkdir "$root"
for row in K0:TS00 K0:TS04 E00:TS00 E00:TS02 E00:TS03 XQ-R:TS00 XQ-R:TS01 XQ-R:spread K1:TS03; do
  out="$root/${row/:/-}"
  bash research/ov_ts/run.sh train --arm "${row%:*}" --treatment "${row#*:}" --microbatch-size "$micro" --probe-every 1 --max-steps 5 --output "$out"
  python - "$out" <<'PY'
import json,sys,pathlib,math
p=pathlib.Path(sys.argv[1])
r=json.loads((p/"train_report.json").read_text())
logs=list(map(json.loads,(p/"probe.jsonl").read_text().splitlines()))
if r["step"]!=5 or r["complete"] or r["skipped"] or len(logs)!=5:
    raise ValueError("Expected 5 valid steps")
if r["treatment"] in ("TS02","TS03") and not any(0<x["visual_postclip_l2"]<math.inf for x in logs):
    raise ValueError("Missing visual gradient")
print(p,r["peak_cuda_mib"],r["seconds_this_invocation"])
PY
done
