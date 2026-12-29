"""Synthetic CPU regression for paired training and text evaluation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shlex
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import run_dual as run
import plan
from test_mseries import encoder


def fixture(root):
    (root/"q").mkdir()
    weights = {}
    for role in ("backbone", "head", "bpe"):
        weights[role+"_file"] = role
        weights[role+"_sha256"] = "a"*64
    (root/"q/weights.json").write_text(json.dumps(weights))
    names = ["road","car","bridge","storage tank","tennis court","plane","basketball court",
             "roundabout","tree","ship","small vehicle","building","grass","house","harbor"]
    rng = np.random.default_rng(9)
    for source in ("isaid", "coco41"):
        folder = root/"data"/source
        folder.mkdir(parents=True)
        vocab = names if source == "isaid" else ["road","car","bridge","airplane"]
        (folder/"classes.json").write_text(json.dumps(vocab))
        manifest = dict(train_classes="classes.json", test_classes="classes.json", ignore_label=255)
        for split, count in (("train", 5 if source=="isaid" else 4), ("val", 2)):
            manifest[split] = []
            for i in range(count):
                key = split+str(i)
                x = rng.integers(0, 256, (32,32,3), dtype=np.uint8)
                y = rng.integers(0,len(vocab),(32,32),dtype=np.uint8)
                y[8,8], y[8,24] = 0,1
                Image.fromarray(x).save(folder/(key+".png"))
                Image.fromarray(y).save(folder/(key+"y.png"))
                manifest[split].append(dict(sample_id=key,file_name=key+".png",sem_seg_file_name=key+"y.png"))
        (folder/"manifest.json").write_text(json.dumps(manifest))
    (root/"q/targets.json").write_text(json.dumps({"targets":{"isaid":{
        "manifest":str(root/"data/isaid/manifest.json")}}}))
    (root/"texts.json").write_text(json.dumps({c:[c+" one", c+" two"] for c in names}))


def check(root):
    fixture(root)
    assert run.sup.filter_vocab(["airplane","tree","plane"], "H2")[0] == ["tree"]
    def invoke(v, stop, resume=False, mode=None):
        cmd = plan.command(root, v, stop, resume, 42, "H1", "isaid" if mode else None,
                           mode or "T0", root/"texts.json" if mode not in (None,"T0","repeat") else None)
        args = shlex.split(cmd)[2:]
        for name, value in dict(size=32, rank=16, steps=4, precision="fp32").items():
            args[args.index("--"+name)+1] = str(value)
        args[args.index("--batch-size")+1] = "2"
        args.extend(["--device","cpu","--workers","0"])
        out = Path(args[args.index("--output")+1])
        run.main(args)
        return out

    for v in run.sup.ARMS:
        out = invoke(v,4)
        state = torch.load(out/"final.pt", weights_only=True)
        if v == "S1":
            ce_weight = state["remote_weight"]
        if v == "S1a":
            assert ce_weight == state["remote_weight"]
        if v == "S2":
            assert state["stats"]["different"] > 0
            out.rename(out.with_name("continuous"))
            invoke(v,2)
            resumed = invoke(v,4,True)
            again = torch.load(resumed/"final.pt", weights_only=True)
            assert state["stats"] == again["stats"]
            assert all(torch.equal(p, again["model"]["head"][k]) for k,p in state["model"]["head"].items())
    import compare_matrix
    summary = root/"runs/summary"
    summary.mkdir()
    for src in ("isaid", "coco41"):
        sha = run.ms.sha256_file
        audit = dict(method="exact encoded image SHA-256", manifest_sha256=sha(root/"data"/src/"manifest.json"),
                     targets={"isaid":dict(matched_targets=0, rows=2, manifest_sha256=sha(root/"data/isaid/manifest.json"))})
        (summary/f"isolation_{src}.json").write_text(json.dumps(audit))
    folders = []
    for mode in run.cross_eval.MODES:
        out = invoke("S2",4,mode=mode)
        folders.append(out.parent)
        result = json.loads((out/"report.json").read_text())
        assert result["holdout"]["held3"] is not None and len(result["class_iou"]) == 15
        assert result["reads"] == (2 if mode=="T5" else 1)
    compare_matrix.compare(root, folders, holdout=True)
    missing = dict(result["class_iou"], bridge=None)
    hold = run.cross_eval.holdout(missing, "H1")
    assert hold["held3"] is None and hold["harmonic"] is None and hold["missing"] == ["bridge"]
    for key in ("precision", "decode_resolution", "dual_code"):
        modified = json.loads(json.dumps(result))
        modified["checkpoint_training"][key] = {} if key == "dual_code" else "changed"
        (out/"report.json").write_text(json.dumps(modified))
        try:
            compare_matrix.compare(root, [folders[0], folders[-1]], holdout=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted mismatched {key}")
    (out/"report.json").write_text(json.dumps(result))
    print("All paired arms, resume, full-vocabulary metrics and text modes passed")


if __name__ == "__main__":
    with TemporaryDirectory() as t, patch.object(run.ms, "load_encoder", lambda *args: encoder()):
        check(Path(t))
