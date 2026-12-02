"""Summarize only predeclared, matched, full-source cross-dataset evaluations."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

EVAL_KEYS=("source","manifest_sha256","vocab_sha256","target_data_sha256","ordered_ids_sha256",
           "eval_classes","ignore_id","size","mode","window","stride","rotations","prompts","images",
           "semantic_groups","weights","dinov3_upstream","code")
TRAIN_KEYS=("source","weights","dinov3_upstream","code","feature_layers","size","seed","batch_size",
            "epochs","lr","qv_lr","weight_decay","warmup","grad_clip","prompts","rank")

def compare(root, arms, datasets):
    if "iSAID" not in datasets or len(datasets)<2 or len(set(datasets))!=len(datasets) or len(set(arms))!=len(arms):
        raise ValueError("Predeclare unique arms, source iSAID and external datasets")
    reference={}
    train_ref=None
    rows=[]
    for arm in arms:
        all_scores={}
        checkpoint=None
        for dataset in datasets:
            path=Path(root)/arm/"eval"/dataset/"report.json"
            r=json.loads(path.read_text())
            if r["dataset"]!=dataset or r["limit"] is not None or r["miou_percent"] is None or r["readout"]!="adapted":
                raise ValueError(f"Not a complete adapted evaluation: {path}")
            t=r["checkpoint_training"]
            if t["variant"]["name"]!=arm or t["limit"] is not None or r["checkpoint_completed_epochs"]!=t["epochs"] or r["checkpoint_seen_images"]!=t["epochs"]*t["source"]["train_images"] or r["checkpoint_step"]!=math.ceil(t["source"]["train_images"]/t["batch_size"])*t["epochs"]:
                raise ValueError(f"Not a completed source checkpoint: {path}")
            if checkpoint is None:checkpoint=r["checkpoint_sha256"]
            elif checkpoint!=r["checkpoint_sha256"]:raise ValueError(f"Inconsistent checkpoint across target datasets: {arm}")
            if train_ref is None:train_ref=t
            elif any(t[k]!=train_ref[k] for k in TRAIN_KEYS):
                raise ValueError(f"Unmatched training protocol: {path}")
            if dataset not in reference:reference[dataset]=r
            elif any(r[k]!=reference[dataset][k] for k in EVAL_KEYS):
                raise ValueError(f"Unmatched evaluation protocol: {path}")
            all_scores[dataset]=r["miou_percent"]
        rows.append({"arm":arm,"source_miou":all_scores["iSAID"],
                     "external_macro_dataset_miou":mean(v for n,v in all_scores.items() if n!="iSAID"),
                     "dataset_miou":all_scores})
    return {"datasets":datasets,"external_mean_rule":"equal weight per predeclared dataset (development only)",
            "rows":rows}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help=".../main")
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--datasets",nargs="+",required=True)
    a=p.parse_args()
    print(json.dumps(compare(a.root,a.arms,a.datasets),indent=2,allow_nan=False))
if __name__=="__main__":main()
