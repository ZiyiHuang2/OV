"""B01 external mask scoring and P01 cross-arm interactions. No model fitting."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from base import legacy, read
from inference import metrics


def external(manifest, index, dataset, groups=None):
    """External model must export target-resolution class-ID masks and their order."""
    data = legacy.ManifestData(manifest, "val", hash_rows=True)
    spec = read(index)
    if not all(spec.get(k) for k in ("model", "weights", "protocol", "classes", "masks")):
        raise ValueError("Declare model, weights, protocol, classes and masks")
    if spec["classes"] != data.classes:
        raise ValueError("Class order mismatch. Remap before scoring")
    if set(spec["masks"]) != {r["sample_id"] for r in data.rows}:
        raise ValueError("Prediction set mismatch")
    k = len(data.classes)
    matrix = torch.zeros(k, k, dtype=torch.long)
    ids, content, predictions = (hashlib.sha256() for _ in range(3))
    for _, label, sid, digest in data:
        path = index.parent/spec["masks"][sid]
        with Image.open(path) as f:
            raw = np.array(f)
        if raw.shape != tuple(label.shape) or raw.dtype.kind not in "iu":
            raise ValueError(f"Expected aligned integer ID mask for {sid}")
        pred = torch.from_numpy(raw.astype(np.int64))
        valid = label != data.ignore
        if ((pred[valid] < 0)|(pred[valid] >= k)).any():
            raise ValueError(f"Invalid class ID on labeled pixel for {sid}")
        matrix += torch.bincount(label[valid]*k+pred[valid], minlength=k*k).reshape(k, k)
        ids.update((sid+"\n").encode())
        content.update(bytes.fromhex(digest))
        predictions.update(bytes.fromhex(legacy.sha256_file(path)))
    return dict(metrics(matrix, data.classes, groups), dataset=dataset, images=len(data),
                ordered_ids_sha256=ids.hexdigest(), target_data_sha256=content.hexdigest(),
                predictions_sha256=predictions.hexdigest(), index_sha256=legacy.sha256_file(index),
                manifest_sha256=data.manifest_sha256, vocab_sha256=data.vocab_sha256,
                eval_classes=data.classes, ignore_id=data.ignore, groups=groups,
                external={k: spec[k] for k in ("model", "weights", "protocol")})


def compare(rows, *, overview=False, require_pair=False, sensitivity=False):
    if any(r.get("stress_only") for r in rows):
        raise ValueError("Stress samples cannot enter performance comparisons")
    if len(rows) < 2:
        raise ValueError("At least two reports required")
    keys = ("ordered_ids_sha256", "target_data_sha256", "vocab_sha256", "images", "ignore_id", "eval_classes")
    first = rows[0]
    for row in rows:
        for key in keys:
            if row[key] is None or row[key] != first[key]:
                raise ValueError(f"Unmatched reports: {key}")
        if row.get("groups") != first.get("groups"):
            raise ValueError("Group definitions differ")
    paired = []
    for row in rows:
        entry = {k: row.get(k) for k in ("miou_percent", "group_miou", "checkpoint_sha256",
                   "mode", "fraction", "window", "stride", "rotations", "precision", "external", "module_intervention")}
        meta = row.get("checkpoint_training", {})
        entry.update(strategy=meta.get("treatment"), model=meta.get("arm", row.get("external", {}).get("model")), size=meta.get("size"))
        paired.append(entry)
    result = {"dataset": first["dataset"], "same_target_images_and_labels": True, "systems": paired,
            "warning": "Shared masks and metric do not establish equal model inputs or supervision."}
    if all("components" in row for row in rows):
        for row, entry in zip(rows, paired):
            if (row["components"]["rule"] != first["components"]["rule"]
                    or row["gt_band_rule"] != first["gt_band_rule"]
                    or row["absent_sha256"] != first["absent_sha256"]
                    or row["joint_absence"]["min_pixels"] != first["joint_absence"]["min_pixels"]):
                raise ValueError("Region rules or verified negatives differ")
            entry.update(gt_band_miou=row["gt_band"]["miou_percent"],
                         interior_miou=row["interior"]["miou_percent"],
                         joint_absence=row["joint_absence"]["pooled"],
                         components=row["components"]["pooled"])
    if all("binary" in row for row in rows):
        fields = ("threshold", "min_alarm_pixels", "absence")
        rule = {k: first["binary"][k] for k in fields}
        for row, entry in zip(rows, paired):
            if any(row["binary"][k] != rule[k] for k in fields) or (
                    row["absent_sha256"] != first["absent_sha256"]):
                raise ValueError("Binary decision rule or verified negatives differ")
            for key in ("mode", "fraction", "window", "stride", "rotations", "precision", "size"):
                if entry[key] != paired[0][key]:
                    raise ValueError("Binary protocol mismatch: "+key)
            if row.get("gt_band_rule") != first.get("gt_band_rule"):
                raise ValueError("Boundary band mismatch")
            if "gt_band" in row:
                entry.update(gt_band_miou=row["gt_band"]["miou_percent"],
                             interior_miou=row["interior"]["miou_percent"])
            entry["binary_macro"] = row["binary"]["macro"]
            entry["binary_micro"] = row["binary"]["micro"]
        result["binary_rule"] = dict(rule, absent_sha256=first["absent_sha256"])
    elif any("binary" in row for row in rows):
        result["binary_omitted"] = "Some reports contain only joint masks"
    from protocol import strict_pair, ARMS
    internal = all(r.get("checkpoint_training", {}).get("arm") in ARMS for r in rows)
    if sensitivity:
        if (len(rows) != 2 or not first.get("checkpoint_sha256") or first.get("module_intervention")
                or not rows[1].get("module_intervention") or any("stages" in r for r in rows)):
            raise ValueError("Expected original eval followed by one intervention")
        for k in ("mode", "window", "stride", "fraction", "rotations", "precision", "checkpoint_sha256",
                  "next_code", "limit", "dataset", "manifest_sha256"):
            if first[k] != rows[1][k]:
                raise ValueError(f"Unpaired sensitivity test: {k}")
        if ("binary" in first) != ("binary" in rows[1]):
            raise ValueError("Query evaluation inconsistent")
        result["sensitivity"] = dict(intervention=rows[1]["module_intervention"],
            intervention_minus_original_pp=rows[1]["miou_percent"]-first["miou_percent"],
            scope="same checkpoint, inference only")
    elif require_pair or (internal and not overview):
        result["ablation"] = strict_pair(rows)
    else:
        result["descriptive_only"] = True
    if len(paired) == 4 and {r["model"] for r in paired} == set(legacy.ARMS):
        for key in ("mode", "fraction", "window", "stride", "rotations", "precision", "size"):
            if any(r[key] != paired[0][key] for r in paired):
                raise ValueError("N series protocol mismatch: "+key)
        meta = first["checkpoint_training"]
        for key in ("source", "weights", "prompts", "code", "epochs", "batch_size", "seed", "rank",
                    "lr", "microbatch_size", "warmup", "augment", "precision", "val_mode", "weight_decay",
                    "lambda_align", "purity", "exclude_align", "train_limit", "val_limit"):
            if any(r["checkpoint_training"][key] != meta[key] for r in rows):
                raise ValueError("N series training mismatch: "+key)
        cells = {r["checkpoint_training"]["arm"]: r for r in rows}
        def effect(values):
            return values["N03"]-values["N02"]-values["N01"]+values["N00"]
        result["interaction_pp"] = effect({a: r["miou_percent"] for a, r in cells.items()})
        if all("stages" in r for r in rows):
            result["by_stage_pp"] = {s: effect({a: r["stages"][s]["miou_percent"]
                                   for a, r in cells.items()}) for s in first["stages"]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    sub = p.add_subparsers(dest="task", required=True)
    ext = sub.add_parser("external")
    ext.add_argument("--index", required=True, type=Path)
    ext.add_argument("--manifest", required=True, type=Path)
    ext.add_argument("--dataset-name", required=True)
    ext.add_argument("--groups", type=Path)
    for command in ("compare", "ablate", "overview", "sensitivity"):
        sub.add_parser(command).add_argument("reports", nargs="+", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.task == "external":
        result = external(a.manifest, a.index, a.dataset_name, read(a.groups) if a.groups else None)
    else:
        result = compare([read(path) for path in a.reports], overview=a.task == "overview",
                         require_pair=a.task == "ablate", sensitivity=a.task == "sensitivity")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    legacy.report(a.output, result)


if __name__ == "__main__":
    main()
