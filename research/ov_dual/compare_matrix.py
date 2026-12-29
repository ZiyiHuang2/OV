"""Compare paired_eval outputs; fail on incomplete, changed or overlapping data."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

DOMAINS = ("dlrsd","loveda","openearth","potsdam","uavid","udd5","vaihingen","vdd","whdld")


def check_isolation(root, report):
    meta = report["checkpoint_training"]
    sources = {"coco41":meta["source"]["manifest_sha256"]}
    if report["split"]:
        sources["isaid"] = meta["remote"]["manifest"]
    for source, digest in sources.items():
        audit = json.loads((root/"runs/summary"/f"isolation_{source}.json").read_text())
        target = audit["targets"][report["dataset"]]
        if (audit["method"] != "exact encoded image SHA-256" or
                audit["manifest_sha256"] != digest or target["manifest_sha256"] != report["manifest_sha256"]
                or target["matched_targets"] or target["rows"] != report["images"]):
            raise ValueError(f"Isolation mismatch: {source} / {report['dataset']}")


def compare(root, folders, holdout=False):
    domains = ("isaid",) if holdout else DOMAINS
    identity, rows, weights = {}, [], {}
    for folder in folders:
        reports = []
        for d in domains:
            r = json.loads((folder/d/"report.json").read_text())
            native = r["variant"] in ("R0", "R1")
            meta = r["pretrained" if native else "checkpoint_training"]
            if r["dataset"] != d or r["limit"] is not None or meta.get("limit") is not None:
                raise ValueError(f"Partial run or wrong dataset: {folder}/{d}")
            if holdout and (not r["split"] or r["holdout"]["harmonic"] is None):
                raise ValueError("Incomplete holdout metrics")
            if not native:
                check_isolation(root, r)
            if meta.get("variant", "V0") != r["variant"] or meta.get("split") != r["split"]:
                raise ValueError("Report disagrees with checkpoint")
            # V0 is the legacy checkpoint. Check shared files even when V3 adds region_model.
            if r["variant"] != "V0":
                for name, digest in meta["dual_code"].items():
                    if identity.setdefault(("file", name), digest) != digest:
                        raise ValueError(f"Code mismatch: {name}")
                if meta["clip_sha256"] and identity.setdefault("clip", meta["clip_sha256"]) != meta["clip_sha256"]:
                    raise ValueError("Different CLIP weights")
            if identity.setdefault(("variant", r["variant"]), meta) != meta:
                raise ValueError("Inconsistent model metadata")
            protocol = [r[k] for k in ("ordered_ids_sha256","target_data_sha256","eval_classes",
                        "manifest_sha256","ignore_id","training_phases","decode_resolution",
                        "size","precision","mode","window","stride","rotations","checkpoint_step","split","prompts","eval_code")]
            protocol.append({k:v for k,v in meta.items() if k not in ("schema","variant","dual_code","clip_sha256")})
            if identity.setdefault(d, protocol) != protocol:
                raise ValueError(f"Unmatched protocol: {folder}/{d}")
            if weights.setdefault(r["variant"],r["checkpoint_sha256"]) != r["checkpoint_sha256"]:
                raise ValueError("Mixed checkpoints within a variant")
            if reports and any(reports[0][k] != r[k] for k in ("variant","text_mode","text_side","phrases_sha256")):
                raise ValueError("Mixed variants or text settings")
            if r["text_mode"] in ("T1","T2","T3","T4","T5"):
                key = ("phrases", "T3" if r["text_mode"] in ("T4","T5") else r["text_mode"])
                if identity.setdefault(key, r["phrases_sha256"]) != r["phrases_sha256"]:
                    raise ValueError("Text bank changed across conditions")
            reports.append(r)
        scores = [item["miou_percent"] for item in reports]
        row = [r["variant"],r["text_side"],r["text_mode"],*scores]
        if holdout:
            row.extend(r["holdout"][k] for k in ("reference12","held3","harmonic"))
        else:
            row.append(mean(scores))
        rows.append(row)
    writer = csv.writer(sys.stdout)
    writer.writerow(["variant","side","mode",*domains,*(["reference12","held3","harmonic"] if holdout else ["mean9"])])
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    compare(Path.cwd(), args.folders, args.holdout)
