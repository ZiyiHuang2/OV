import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch

import crop_replay as cr
import gradient_probe as gp

pilot = gp.use_repo(os.environ["OV_ROOT"])
from test_next import batch, cfg, MockTextEncoder
from ke_losses import Objective
from multiview import train_collate, pull_global


class StrategyTests(unittest.TestCase):
    def test_original_coordinate_replay(self):
        transforms = set()
        for h,w in [(65,87),(80,120),(127,95),(64,64)]:
            y = torch.arange(h*w).reshape(h,w)
            for i in range(8):
                sid = f"geometry-{i}"
                for ep,(r,f,s,boxes) in enumerate(cr.draws(h,w,sid)):
                    transforms.add((r,f))
                    expected = train_collate([(torch.zeros(3,h,w),y,sid,"")],size=64,
                                   classes=5,ignore=-1,seed=42,epoch=ep,augment="d4")
                    a,b = boxes["uniform"]
                    local = cr.resize(cr.d4(y[a:a+s, b:b+s],r,f),64)
                    self.assertTrue(torch.equal(local,expected["local_label"][0]))
                    self.assertTrue(torch.equal(cr.resize(cr.d4(y,r,f),64),expected["global_label"][0]))
        self.assertEqual(len(transforms), 8)

    def test_areas(self):
        for h,w in [(61,98), (512,1024), (2048,2048)]:
            steps = list(cr.draws(h,w,"a"))
            for name in ("strata","corners","uniform"):
                ref = np.zeros((h,w),dtype=bool)
                boxes = [(*b[name],s) for _,_,s,b in steps]
                for a,b,s in boxes:
                    ref[a:a+s,b:b+s] = True
                self.assertEqual(cr.union_area(boxes),ref.sum())

    def test_raw_mask_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            arr = np.full((65,97),255,dtype=np.uint8)
            arr[:4,:4] = 1
            arr[24:36,24:36] = 1
            arr[36:52,36:52] = 0
            Image.fromarray(arr).save(root/"mask.png")
            Image.fromarray(np.full_like(arr,255)).save(root/"empty.png")
            (root/"c.json").write_text('["large","small","absent"]')
            m = dict(train_classes="c.json",ignore_label=255,
                     train=[dict(sem_seg_file_name=f,sample_id=f) for f in ("mask.png","empty.png")])
            (root/"m.json").write_text(json.dumps(m))
            z = cr.audit(root/"m.json",2)
            for settings in z["results"].values():
                self.assertEqual(settings["small"]["components"],2)
                self.assertEqual(settings["small"]["small"],2)
                self.assertEqual(settings["large"]["small"],0)
                self.assertEqual(settings["large"]["never_global"],0)
                self.assertIsNone(settings["absent"]["never_local_rate"])

    def test_k0_loss_and_parameter_gradient(self):
        torch.manual_seed(15)
        model = pilot.NModel(MockTextEncoder(), "N00", 64, 8).eval()
        text = model.encoder.text_features(list("abcde"), pilot.legacy.PROMPTS)
        data = batch()
        n = [int((data[k+"_label"]!=255).sum()) for k in ("global","local")]
        original = Objective(model, cfg(), 255, n, False, False)
        score = original(original.forward(data,text),data,None,1.)[0].segmentation
        out = model(data["global_image"],data["local_image"],text,data["box"])
        l = gp.losses(out,data,n,255)
        torch.testing.assert_close(l["T00"],score,atol=0,rtol=0)
        params = [p for p in model.parameters() if p.requires_grad]
        for a,b in zip(torch.autograd.grad(l["T00"],params),torch.autograd.grad(score,params)):
            torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_effective_batch(self):
        model = pilot.NModel(MockTextEncoder(),"N00",64,8).eval()
        text = model.encoder.text_features(list("abcde"), pilot.legacy.PROMPTS)
        data = batch()
        data["local_label"][0].fill_(255)
        def run(micro):
            return gp.one_batch(model,data,text,255,torch.device("cpu"),micro,False)
        small, big = run(1), run(3)
        self.assertEqual(small["local_decision_counts"],big["local_decision_counts"])
        for k in small["ce"]:
            self.assertAlmostEqual(small["ce"][k],big["ce"][k],places=5)
            self.assertAlmostEqual(small["preclip"]["all"][k]["norm"],
                                   big["preclip"]["all"][k]["norm"],places=4)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertLess(big["midpoint_relative_error"],1e-5)
        data["local_label"].fill_(255)
        self.assertTrue(run(1)["skipped"])

    def test_exact_disagreement_and_asymmetry(self):
        torch.manual_seed(42)
        a,b = (torch.randn(32,35,dtype=torch.float64,requires_grad=True) for _ in range(2))
        y = torch.randint(35,(32,))
        def nll(z):
            return torch.nn.functional.cross_entropy(z,y,reduction="none")
        d = -torch.logsumexp(.5*(a.log_softmax(1)+b.log_softmax(1)),1)
        f = nll((a+b)/2)
        change = .25*(nll(b)-f)
        decomposed = .25*d+.125*(nll(b)-nll(a))
        self.assertTrue(bool((d>=0).all()))
        torch.testing.assert_close(change,decomposed)
        for v,w in zip(torch.autograd.grad(change.sum(),(a,b)),torch.autograd.grad(decomposed.sum(),(a,b))):
            torch.testing.assert_close(v,w)

    def test_identical_responses(self):
        z = torch.randn(3,35)
        p = z.softmax(1)
        torch.testing.assert_close((p*p).sqrt().sum(1),torch.ones(3))

    def test_colored_disagreement_and_ledger(self):
        torch.manual_seed(11)
        model = pilot.NModel(MockTextEncoder(), "N00", 64, 8).eval()
        data,text = gp.colored_fixture(model.encoder)
        scores = gp.one_batch(model,data,text,255,torch.device("cpu"),1,False)
        c = scores["local_decision_counts"]
        self.assertGreater(min(c["global_only"],c["local_only"]), 0)
        self.assertEqual(c["fused_correct"],c["local_only"]+c["both"]+c["fused_rescues_local"]-c["fused_breaks_local"])

    def test_paired_gradient_signs(self):
        rows = gp.counterexample()
        first, last = [r["absolute_local_target_gradient"] for r in (rows[0],rows[-1])]
        self.assertGreater(first["T00"],last["T00"])
        self.assertAlmostEqual(first["T00"]+last["T00"],.25,places=6)
        for row in (first,last):
            self.assertAlmostEqual(row["T02"],.5*(row["T00"]+row["T01"]),places=6)


if __name__ == "__main__":
    unittest.main()
