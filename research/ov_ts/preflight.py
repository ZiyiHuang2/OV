"""Source-run diagnostics only. No ranking, checkpoint selection or target data."""
import argparse
from collections import defaultdict
import heapq
import json
from pathlib import Path

import numpy as np
from PIL import Image


def largest(data, n, extra_count, mode):
    """Scan headers before decoding the largest complete images."""
    def headers():
        for row in data.rows:
            with Image.open(data.root / row["file_name"]) as im:
                w, h = im.size
            yield w*h, w, h, row
    selected = heapq.nlargest(n, headers(), key=lambda x: x[0])
    data.rows = [r for _, _, _, r in selected]
    k = len(data.classes)
    channels = 5*k + (2*(k+extra_count) if extra_count else 0)
    copies = 2 if mode == "whole_plus_slide" else 1
    return [dict(sample_id=r["sample_id"], height=h, width=w,
                 fp32_stage_maps_only_mib=area*4*channels*copies/2**20)
            for area, w, h, r in selected]


def summarize(folder, after=1):
    report = json.loads((folder/"train_report.json").read_text())
    names = report["source"]["classes"]
    rows = [json.loads(line) for line in (folder/"probe.jsonl").read_text().splitlines()]
    steps = [r["step"] for r in rows]
    if not steps or steps != sorted(set(steps)) or steps[-1] > report["step"]:
        raise ValueError("Stale or unordered probes")
    values = defaultdict(list)
    counts = {}
    anchors = {}
    zero_space_steps = []
    used = []
    for r in rows:
        if r["step"] <= after or r["skipped"]:
            continue
        used.append(r["step"])
        for k in ("seg", "aux", "ce", "weighted_bce", "weighted_kd", "weighted_space", "preclip_norm", "clip_factor", "abs_error", "teacher_rms",
                  "student_rms", "teacher_peak", "outside_delta", "spatial_coverage"):
            if k in r:
                values[k].append(r[k])
        for name, norm in r.get("layer_grad_l2", {}).items():
            values["grad_l2."+name].append(norm)
        for group in ("gradients", "branches"):
            for branch, metrics in r.get(group, {}).items():
                for metric, x in metrics.items():
                    if x is not None:
                        values[f"{branch}.{metric}"].append(x)
        for view, classes in r.get("anchor_counts", {}).items():
            for c, row in classes.items():
                cell = anchors.setdefault(view, {}).setdefault(names[int(c)], {})
                for key, value in row.items():
                    cell[key] = cell.get(key, 0) + value
        for view, entry in r.get("detail_audit", {}).items():
            for key, val in entry["total"].items():
                if val is not None:
                    values[f"detail.{view}.{key}"].append(val)
        if r.get("spatial_coverage") == 0:
            zero_space_steps.append(dict(step=r["step"], **r["branches"]["space"]))
        for view, classes in r.get("coverage_counts", {}).items():
            for c, sizes in classes.items():
                by_size = counts.setdefault(view, {}).setdefault(names[int(c)], {})
                for size, counters in sizes.items():
                    cell = by_size.setdefault(size, {})
                    for k, v in counters.items():
                        cell[k] = cell.get(k, 0)+v
    if not used:
        raise ValueError(f"No usable probes after step {after} in {folder}")
    for classes in counts.values():
        for sizes in classes.values():
            for cell in sizes.values():
                sites = cell["sampled_sites"]
                cell["coverage_valid_sites"] = cell["supervised_sites"]/sites if sites else None
                if "informative_sites" in cell:
                    cell["informative_fraction"] = cell["informative_sites"]/sites if sites else None
                cell["component_retention"] = cell["represented"]/cell["components"]
    for classes in anchors.values():
        for row in classes.values():
            for key in ("top1_or_tie", "dominated", "dominated_gt_3_75"):
                row[key+"_fraction"] = row[key]/row["sites"]
    stats = {}
    for key, data in values.items():
        lo, med, hi = np.percentile(data, [10, 50, 90]).tolist()
        stats[key] = dict(n=len(data), p10=lo, median=med, p90=hi, last=data[-1])
    warmup = report["warmup"]
    return dict(warmup_steps=warmup, post_warmup_probes=sum(s > warmup for s in used),
                run=str(folder), arm=report["arm"], recipe=report["recipe"],
                seed=report["seed"], step=report["step"], complete=report["complete"],
                skipped_total=report["skipped"], peak_cuda_mib=report["peak_cuda_mib"],
                sampled_steps=used, signals=stats, anchor_support=anchors, coverage=counts, no_supervision=zero_space_steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--after-step", type=int, default=1)
    args = p.parse_args()
    print(json.dumps([summarize(f, args.after_step) for f in args.folders],
                     ensure_ascii=False, indent=2, allow_nan=False))
