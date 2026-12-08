"""End-to-end training/evaluation lifecycle with synthetic manifests and encoder."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

import run_nseries as runner
from nmodel import NModel
from test_nseries import FakeEncoder


class MockTextEncoder(FakeEncoder):
    def text_features(self,classes,prompts):
        gen=torch.Generator().manual_seed(7)
        return F.normalize(torch.randn(len(classes),self.dim,generator=gen),dim=-1).to(self.scale.device)


def fake_new_model(a,device,arm,rank,size):
    torch.manual_seed(a.seed)
    enc=MockTextEncoder()
    torch.manual_seed(a.seed)
    return NModel(enc,arm,size,rank).to(device)


def manifest(root, name, train_n, val_n):
    classes=["building","car","road","vegetation","background"]
    (root/"classes.json").write_text(json.dumps(classes))
    m={"train_classes":"classes.json","test_classes":"classes.json","ignore_label":255}
    for split,n in (("train",train_n),("val",val_n)):
        m[split]=[]
        for i in range(n):
            stem=f"{name}_{split}_{i}"
            # Four stripe classes, no unlabeled region used as negative.
            rng=np.random.default_rng(i+5)
            im=rng.integers(0,256,(40,48,3),dtype=np.uint8)
            label=(np.arange(40)[:,None]+np.zeros((40,48),dtype=np.int64))//10
            Image.fromarray(im).save(root/f"{stem}.png")
            Image.fromarray(label.astype(np.uint8)).save(root/f"{stem}_label.png")
            m[split].append({"sample_id":stem,"file_name":f"{stem}.png",
                             "sem_seg_file_name":f"{stem}_label.png"})
    path=root/f"{name}.json";path.write_text(json.dumps(m));return path


class Lifecycle(unittest.TestCase):
    def test_source_only_best_latest_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            source=manifest(root,"source",3,1)
            target=manifest(root,"target",1,1)
            common=["--source-manifest",str(source),"--source-name","synthetic",
                   "--dinov3-repo",td,"--backbone",td,"--head",td,"--bpe",td,
                   "--backbone-sha256","0"*64,"--head-sha256","1"*64,"--bpe-sha256","2"*64,
                   "--precision","fp32","--device","cpu","--size","64","--rank","8",
                   "--batch-size","2","--microbatch-size","1","--epochs","2",
                   "--workers","0","--val-mode","whole","--save-every","1"]
            dev=torch.device("cpu");identity=runner.source_identity(source)
            with patch.object(runner,"new_model",fake_new_model):
                for tag in ("full","resume"):
                    out=root/tag;out.mkdir()
                    args=["train","--output",str(out),"--arm","N03",*common]
                    runner.seed_everything(42)
                    if tag=="full":
                        runner.train(runner.parse(args),dev,identity)
                    else:
                        runner.train(runner.parse(args+["--max-steps","1"]),dev,identity)
                        self.assertFalse((out/"best.pt").exists())
                        runner.seed_everything(42)
                        runner.train(runner.parse(args+["--resume"]),dev,identity)
                    self.assertEqual(sorted(p.name for p in out.glob("*.pt")),["best.pt","latest.pt"])
                one=torch.load(root/"full"/"latest.pt",weights_only=True)
                two=torch.load(root/"resume"/"latest.pt",weights_only=True)
                self.assertEqual((one["step"],one["epoch"],one["seen"]),(4,2,6))
                self.assertEqual((two["step"],two["epoch"],two["seen"]),(4,2,6))
                for group in ("head","cross"):
                    for k,v in one["model"][group].items():
                        torch.testing.assert_close(v,two["model"][group][k],rtol=0,atol=0)
                out=root/"evaluation";out.mkdir()
                a=runner.parse(["eval","--output",str(out),"--checkpoint",str(root/"full"/"best.pt"),
                               "--manifest",str(target),"--dataset-name","toy","--mode","whole",*common])
                runner.evaluate(a,dev,identity)
                report=json.loads((out/"report.json").read_text())
                self.assertEqual(report["images"],1)
                self.assertEqual(report["dataset"],"toy")
                self.assertIsNotNone(report["target_data_sha256"])


if __name__=="__main__":
    unittest.main(verbosity=2)
