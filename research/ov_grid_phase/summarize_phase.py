"""Print aggregate scores to CSV without exporting private sample IDs or paths."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def scores(cm):
    tp = cm.diagonal()
    gt = cm.sum(1)
    union = gt + cm.sum(0) - tp
    iou = 100 * tp / np.maximum(1, union)
    return [iou[mask].mean() if mask.any() else np.nan for mask in (union > 0, gt > 0)]


def accuracy(cm):
    return 100 * cm.trace() / cm.sum() if cm.sum() else np.nan


def summarize(root):
    stats = json.loads((root / "metrics.json").read_text())
    fixes = stats["edge_fixes"]
    with np.load(root / "counts.npz") as data:
        totals = {k: data[k].sum(0) for k in data.files if "/" in k}
    for key, cm in totals.items():
        zone, name = key.split("/")
        if zone != "center":
            continue
        edge = totals[f"edge/{name}"]
        values = [*scores(cm), accuracy(edge), accuracy(cm-edge)]
        full = totals.get(f"full/{name}")
        values.extend(scores(full) if full is not None else [np.nan, np.nan])
        overlap = np.nan
        if name.startswith("local_"):
            s = name.split("_")[1]
            n0 = sum(row["0"][0] for row in fixes)
            ns, both = np.sum([row[s] for row in fixes], axis=0)
            union = n0 + ns - both
            if union:
                overlap = 100 * both / union
        yield name, np.array([*values, overlap])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    root = parser.parse_args().output
    paths = sorted(p.parent for p in Path(root).glob("*/metrics.json"))
    if not paths:
        parser.error("No completed dataset found")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "method", "center_miou", "center_gt_miou", "edge_acc",
                     "interior_acc", "full_miou", "full_gt_miou", "edge_fix_jaccard"])
    results = {p.name: dict(summarize(p)) for p in paths}
    names = next(iter(results.values())).keys()
    results["equal_mean"] = {k: np.mean([r[k] for r in results.values()], axis=0) for k in names}
    for dataset, row in results.items():
        for name, values in row.items():
            writer.writerow([dataset, name, *(f"{v:.5f}" if np.isfinite(v) else "" for v in values)])


if __name__ == "__main__":
    main()
