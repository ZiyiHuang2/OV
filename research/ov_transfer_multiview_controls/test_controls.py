import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import controls as c
from next_model import NextModel
from test_nseries import FakeEncoder
from test_runner import manifest, fake_new_model
from nmodel import NModel
from run_nseries import make_meta, source_identity, parse as nparse
from encoder import sha256_file
from inference import infer


class ControlTests(unittest.TestCase):
    def historical(self):
        torch.manual_seed(42)
        enc=FakeEncoder()
        model=NextModel(copy.deepcopy(enc),"A04-P10",rank=8,size=64).eval()
        with torch.no_grad():
            model.head.legacy.adapter.up[-1].weight.normal_(0,.03)
            model.head.legacy.decoder.out.weight.normal_(0,.03)
        new=NModel(copy.deepcopy(enc),"N00",size=64,rank=8).eval()
        return model,c.import_legacy_head(new,{"model":model.export()})

    def test_strict_import_and_fixed_legacy_inference(self):
        old,new=self.historical()
        image=torch.rand(1,3,40,48)*255
        text=torch.nn.functional.normalize(torch.randn(5,32),dim=-1)
        a=SimpleNamespace(window=32,stride=16,fraction=.5,rotations=[0,90])
        bank=(text,None,None)
        for mode in ("whole","slide","whole_plus_slide"):
            expected=infer(lambda im,_:old(im,bank)["logits"],image,text,mode,32,16,[0,90])
            actual=c.predict(new,image,text,"fixed",mode,a)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        state={"model":old.export()}
        state["model"]["encoder_delta"]={"invalid":torch.zeros(1)}
        with self.assertRaises(ValueError):
            c.import_legacy_head(new,state)

    def test_relative_window_count(self):
        for h,w,old,new in ((256,256,1,9),(384,384,1,9),(512,512,1,9),
                           (1024,1024,9,9),(2748,4000,150,150)):
            self.assertEqual(c.counts(h,w,"fixed","whole_plus_slide",.5,512,256),(1,old))
            self.assertEqual(c.counts(h,w,"relative","whole_plus_slide",.5,512,256),(1,new))
        _,m=self.historical()
        text=torch.nn.functional.normalize(torch.randn(5,32),dim=-1)
        a=SimpleNamespace(window=32,stride=16,fraction=.5,rotations=[0])
        image=torch.rand(1,3,40,48)*255
        before=m.encoder.calls
        y=c.predict(m,image,text,"relative","whole_plus_slide",a)
        self.assertEqual(y.shape,(1,5,40,48))
        self.assertEqual(m.encoder.calls-before,sum(c.counts(40,48,"relative","whole_plus_slide",.5,32,16)))

    def meta(self,source,args):
        deps={}
        for section,dirname,files in (
            ("legacy","ov_transfer",("core.py","configs.py","encoder.py","inference.py")),
            ("legacy","clip_dinov3",("combination_core.py","semantic_exchange.py")),
            ("next","ov_transfer_next",("next_core.py","next_model.py","text_bank.py"))):
            deps.setdefault(section,{}).update({x:sha256_file(c.ROOT/dirname/x) for x in files})
        return {"schema":"mseries-v2-2","arm":"A04-P10","tune":"frozen",
            "upsampler":"guided","decode_resolution":"grid4","anyup_identity":None,
            "descriptions_sha256":None,"prompts":list(c.PROMPTS),"weights":args.hashes,
            "source":c.legacy_source(source,args.source_name),"size":args.size,"rank":args.rank,
            "limit":None,"steps":100,"code":deps}

    def test_metadata_compatibility(self):
        source={"manifest":"m","train_vocab":"v","classes":["car"],"train_images":10,"ignore":255}
        args=SimpleNamespace(hashes={"head":"h"},source_name="toy",size=64,rank=8)
        state={"kind":"eval","meta":self.meta(source,args),"step":80}
        c.check_a04_metadata(state,source,args)
        for key,value in (("arm","M05"),("limit",2),("size",384)):
            invalid=copy.deepcopy(state);invalid["meta"][key]=value
            with self.assertRaises(ValueError):
                c.check_a04_metadata(invalid,source,args)
        invalid=copy.deepcopy(state);invalid["meta"]["code"]["legacy"]["core.py"]="bad"
        with self.assertRaises(ValueError):
            c.check_a04_metadata(invalid,source,args)

    def test_end_to_end_readonly_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);src=manifest(d,"src",3,1);target=manifest(d,"target",1,2)
            source=source_identity(src)
            common=["--source-manifest",str(src),"--source-name","toy",
                "--dinov3-repo",tmp,"--backbone",tmp,"--head",tmp,"--bpe",tmp,
                "--backbone-sha256","0"*64,"--head-sha256","1"*64,"--bpe-sha256","2"*64,
                "--precision","fp32","--device","cpu","--size","64","--rank","8",
                "--workers","0","--window","32","--stride","16"]
            old,_=self.historical()
            ck=d/"old.pt"
            a=c.parse(["a04-eval",*common,"--output",str(d/"fix"),"--checkpoint",str(ck),
                       "--manifest",str(target),"--dataset-name","t","--window-rule","fixed"])
            torch.save({"kind":"eval","meta":self.meta(source,a),"step":50,"model":old.export()},ck)
            ckhash=sha256_file(ck)
            def bank(enc,classes,prompts):
                return enc.text_features(classes,prompts),None,None
            reports=[]
            with patch.object(c,"new_model",fake_new_model),patch.object(c,"build_text_bank",bank):
                for mode in ("fixed","relative"):
                    args=c.parse(["a04-eval",*common,"--output",str(d/mode),"--checkpoint",str(ck),
                                  "--manifest",str(target),"--dataset-name","t","--window-rule",mode])
                    args.output.mkdir();c.a04_control(args,torch.device("cpu"),source)
                    reports.append(json.loads((args.output/"report.json").read_text()))
                self.assertEqual(reports[0]["checkpoint_sha256"],reports[1]["checkpoint_sha256"])
                self.assertEqual(reports[0]["target_data_sha256"],reports[1]["target_data_sha256"])
                self.assertGreater(reports[1]["local_windows"],reports[0]["local_windows"])
                self.assertEqual(sha256_file(ck),ckhash)
                meta=make_meta(nparse(["train",*common,"--arm","N03","--output",str(d/"smoke")]),source,3)
                model=fake_new_model(a,torch.device("cpu"),"N03",8,64)
                nc=d/"latest.pt"
                torch.save({"kind":"resume","meta":meta,"step":1,"model":model.export()},nc)
                args=c.parse(["n-preflight",*common,"--output",str(d/"preflight"),"--checkpoint",str(nc),
                              "--manifest",str(target)])
                args.output.mkdir();c.n_preflight(args,torch.device("cpu"),source)
                pre=json.loads((args.output/"preflight.json").read_text())
                self.assertEqual(pre["samples"][0]["height"],40)
                self.assertEqual(pre["samples"][0]["width"],48)
                self.assertNotIn("miou_percent",pre)
                self.assertEqual(pre["step"],1)


if __name__=="__main__":
    unittest.main(verbosity=2)
