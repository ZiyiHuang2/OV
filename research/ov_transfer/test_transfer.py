"""CPU mechanism and protocol tests, including true upstream blocks when provided."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import json

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from configs import VARIANTS, resolve
from core import TransferHead, TextToVisual, unit, map_grid, cosine, partitions
from objectives import objective, patch_histogram
from encoder import DenseEncoder, QVDelta
from data import ManifestData
from inference import infer, starts, metrics
from run_transfer import TransferModel, seed_everything, train, schedule

torch.set_num_threads(2)

def fixture(dim=32,grid=(3,5),batch=2,classes=4):
    g=torch.Generator().manual_seed(717)
    raw=torch.randn(batch,grid[0]*grid[1],dim,generator=g)
    layers=tuple(torch.randn(raw.shape,generator=g) for _ in range(3))+(raw,)
    text=torch.randn(classes,dim,generator=g)
    labels=torch.randint(classes,(batch,11,13),generator=g)
    labels[:,0,:]=255
    return raw,layers,unit(text),grid,labels

def head(variant,dim=32,rank=16):
    torch.manual_seed(42)
    return TransferHead(resolve(variant),dim,rank=rank)

def call(model,f):
    raw,layers,text,grid,labels=f
    return model(raw,layers,text,grid,labels.shape[-2:],torch.tensor(12.))

class TestArms(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(VARIANTS),17)
        self.assertTrue(resolve("B02","A05-Dynamic").region)
        self.assertEqual(resolve("B02","A05-Dynamic").layer_match,"dynamic")
        self.assertEqual(resolve("M01",combination=("A04","B01","C-X02","T06")).supervision,"patch")
        for bad in [("A01","A03"),("T01","B01"),("A00","T01","T02"),("A04","T05")]:
            with self.assertRaises(ValueError): resolve("M01",combination=bad)

    def test_initial_native_parity_and_shared_state(self):
        f=fixture()
        raw,layers,text,grid,labels=f
        baseline=F.interpolate(map_grid(12*cosine(raw,text),grid),labels.shape[-2:],mode="bilinear",align_corners=False)
        base=head("A00")
        for arm in VARIANTS:
            with self.subTest(arm=arm):
                m=head(arm)
                torch.testing.assert_close(call(m,f)["logits"],baseline,atol=4e-6,rtol=2e-5)
                for n,p in base.state_dict().items(): self.assertTrue(torch.equal(p,m.state_dict()[n]),n)
        a,b=head("A01"),head("A03")
        for n,p in a.interaction.to_visual.state_dict().items():
            self.assertTrue(torch.equal(p,b.interaction.to_visual.state_dict()[n]))
        a,b=head("A02"),head("A03")
        for n,p in a.interaction.to_text.state_dict().items():
            self.assertTrue(torch.equal(p,b.interaction.to_text.state_dict()[n]))

    def test_all_arms_train_and_reorder(self):
        f=fixture()
        raw,layers,text,grid,labels=f
        for arm in VARIANTS:
            with self.subTest(arm=arm):
                m=head(arm)
                before={n:p.detach().clone() for n,p in m.named_parameters()}
                opt=torch.optim.AdamW(m.parameters(),lr=.003)
                max_grad={n:0. for n,p in m.named_parameters()}
                for _ in range(4):
                    opt.zero_grad(set_to_none=True)
                    r=call(m,f)
                    loss,parts=objective(r,labels,text,grid,torch.tensor(12.),255,m.variant.supervision)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for n,p in m.named_parameters():
                        self.assertIsNotNone(p.grad,n)
                        self.assertTrue(torch.isfinite(p.grad).all(),n)
                        max_grad[n]=max(max_grad[n],float(p.grad.abs().max()))
                    opt.step()
                groups={n.split(".")[0] for n in max_grad}
                for group in groups:
                    self.assertTrue(any(v>0 for n,v in max_grad.items() if n.startswith(group+".")),group)
                    self.assertTrue(any(not torch.equal(before[n],p) for n,p in m.named_parameters() if n.startswith(group+".")),group)
                m.eval()
                with torch.no_grad():
                    out=call(m,f)["logits"]
                    perm=torch.tensor([2,0,3,1])
                    x=m(raw,layers,text[perm],grid,labels.shape[-2:],torch.tensor(12.))["logits"]
                    torch.testing.assert_close(x,out[:,perm],atol=2e-5,rtol=3e-5)
                    for k in (1,7,15,23):
                        t=torch.randn(k,raw.shape[-1])
                        x=m(raw,layers,t,grid,labels.shape[-2:],torch.tensor(12.))["logits"]
                        self.assertEqual(x.shape,(len(raw),k,*labels.shape[-2:]))
                        self.assertTrue(torch.isfinite(x).all())
                loaded=head(arm); loaded.load_state_dict(m.state_dict(),strict=True); loaded.eval()
                torch.testing.assert_close(call(loaded,f)["logits"],call(m,f)["logits"],rtol=0,atol=0)

    def test_interaction_really_changes_features_and_vocab_independence_predecoder(self):
        f=fixture()
        raw,layers,text,grid,labels=f
        for arm in ("A01","A02","A03","A04","A05-Dynamic","B02"):
            with self.subTest(arm=arm):
                m=head(arm)
                # Bypass zero-init for a nontrivial counterfactual.
                with torch.no_grad():
                    for name,p in m.named_parameters():
                        if name.endswith("up.weight"): p.normal_(std=.02)
                r=call(m,f)["coarse_logits"]
                add=torch.randn(3,text.shape[-1])
                r2=m(raw,layers,torch.cat((text,add)),grid,labels.shape[-2:],torch.tensor(12.))["coarse_logits"]
                torch.testing.assert_close(r,r2[:,:len(text)],atol=2e-5,rtol=2e-5)
                self.assertGreater((r-call(head("A00"),f)["coarse_logits"]).abs().max(),1e-4)

    def test_serial_parallel_are_matched_but_different(self):
        a,b=head("C-X01"),head("C-X02")
        for n,p in a.state_dict().items(): self.assertTrue(torch.equal(p,b.state_dict()[n]),n)
        with torch.no_grad():
            a.aggregation.out.weight.normal_(std=.1)
            b.load_state_dict(a.state_dict())
        self.assertGreater((call(a,fixture())["coarse_logits"]-call(b,fixture())["coarse_logits"]).abs().max(),1e-5)

    def test_exact_low_rank_cosine(self):
        f=fixture();v,_,t,grid,_=f
        m=TextToVisual(v.shape[-1],8,chunk=2)
        with torch.no_grad(): m.up.weight.normal_(std=.1)
        v=unit(v);t=unit(t)[None].expand(len(v),-1,-1)
        B,N,D=v.shape
        keys=F.unfold(map_grid(unit(m.k(v)),grid),3,padding=1).reshape(B,8,9,N).permute(0,3,2,1)
        vals=F.unfold(map_grid(m.val(v),grid),3,padding=1).reshape(B,8,9,N).permute(0,3,2,1)
        q=unit(unit(m.qv(v))[:,:,None]+unit(m.qt(t))[:,None])
        mask=F.unfold(v.new_ones((1,1,*grid)),3,padding=1).transpose(1,2).bool()
        att=(6*torch.einsum("bnkr,bnsr->bnks",q,keys)).masked_fill(~mask[:,:,None],-torch.inf).softmax(-1)
        h=torch.einsum("bnks,bnsr->bnkr",att,vals)*m.channel(t).sigmoid()[:,None]
        explicit=(unit(v[:,:,None,:]+m.up(h))*t[:,None]).sum(-1)
        torch.testing.assert_close(m(v,t,grid),explicit,rtol=2e-5,atol=1e-6)

    def test_region_partition_coverage(self):
        f=fixture()
        for groups in partitions(f[0],f[3]):
            self.assertEqual(len(groups),3)
            for ids in groups:
                self.assertEqual(ids.numel(),f[0].shape[1])
                self.assertTrue((torch.bincount(ids)>0).all())

    def test_compositions(self):
        for variant in (resolve("B02","A05-Dynamic"),resolve("M01",combination=("A04","B01","T06")),
                        resolve("M02",combination=("A05-Dynamic","B01","C-X02","T05"))):
            m=TransferHead(variant,32,rank=8)
            r=call(m,fixture())
            self.assertTrue(torch.isfinite(r["logits"]).all())
            r["logits"].mean().backward()


class TestProtocol(unittest.TestCase):
    def test_ignore_and_patch_soft(self):
        logits=torch.tensor([[[2.,0.],[0.,2.]]],requires_grad=True)
        lab=torch.tensor([[[0,1,255,255],[0,0,255,255]]])
        v,num=patch_histogram(logits,lab,(1,2),255)
        expected=-(torch.tensor([.75,.25])*logits[0,0].log_softmax(0)).sum()
        torch.testing.assert_close(v,expected)
        v.backward()
        self.assertEqual(float(logits.grad[0,1].abs().sum()),0.)
        for mode in ("ce","bce"):
            pixel=torch.randn(1,2,2,4,requires_grad=True)
            loss,_=objective({"logits":pixel},lab,torch.randn(2,32),(1,2),torch.tensor(2.),255,mode)
            loss.backward()
            self.assertEqual(float(pixel.grad[...,2:].abs().sum()),0.)

    def test_tiling_and_rotation(self):
        x=torch.arange(3*13*17).reshape(1,3,13,17).float()
        t=torch.zeros(2,32)
        expected=x[:,:2]
        for mode in ("whole","slide","whole_plus_slide"):
            torch.testing.assert_close(infer(lambda x,t:x[:,:2],x,t,mode,8,5,(0,90,180,270)),expected,atol=0,rtol=0)
        self.assertEqual(starts(17,8,5),[0,5,9])

    def test_metric(self):
        r=metrics(torch.tensor([[6,4],[1,9]]),["A","B"],{"related":["A"],"new":["B"]})
        self.assertAlmostEqual(r["class_iou"]["A"],600/11)
        self.assertAlmostEqual(r["class_recall"]["A"],60.)
        with self.assertRaises(ValueError): metrics(torch.eye(2),["A","B"],{"bad":["A"]})

    def test_manifest(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            Image.fromarray(np.zeros((8,9,3),np.uint8)).save(p/"x.png")
            Image.fromarray(np.zeros((8,9),np.uint8)).save(p/"y.png")
            (p/"classes.json").write_text('["car","road"]')
            (p/"manifest.json").write_text(json.dumps({"test_classes":"classes.json","ignore_label":255,
               "val":[{"sample_id":"one","file_name":"x.png","sem_seg_file_name":"y.png"}]}))
            x,y,name,digest=ManifestData(p/"manifest.json","val",hash_rows=True)[0]
            self.assertEqual(tuple(x.shape),(3,8,9));self.assertEqual(len(digest),64)
            Image.fromarray(np.full((8,9),8,np.uint8)).save(p/"y.png")
            with self.assertRaises(ValueError): ManifestData(p/"manifest.json","val")[0]

    def test_qv_delta_no_k_decay(self):
        base=nn.Linear(8,24)
        m=QVDelta(base)
        x=torch.randn(2,3,8)
        initial=base(x).detach()
        torch.testing.assert_close(m(x),initial,rtol=0,atol=0)
        before=base.weight.detach().clone()
        opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.1)
        m(x).square().mean().backward();opt.step()
        self.assertTrue(torch.equal(base.weight,before))
        torch.testing.assert_close(m(x)[...,8:16],initial[...,8:16],atol=0,rtol=0)
        self.assertGreater(float((m(x)[...,:8]-initial[...,:8]).abs().max()),0.)

    def test_schedule(self):
        self.assertAlmostEqual(schedule(0,11310,300),1/300)
        self.assertAlmostEqual(schedule(299,11310,300),1.)
        self.assertAlmostEqual(schedule(11309,11310,300),.1)


class TinyTokenizer:
    def tokenize(self,strings):
        return torch.tensor([[1,len(s)%17+1,19,0] for s in strings])

class TinyData(torch.utils.data.Dataset):
    classes=["ship","car","road"]
    ignore=255
    def __len__(self):return 5
    def __getitem__(self,i):
        g=torch.Generator().manual_seed(i+20)
        return torch.randint(0,256,(3,32,32),generator=g,dtype=torch.uint8),torch.randint(3,(16,16),generator=g).repeat_interleave(2,0).repeat_interleave(2,1),str(i),""


@unittest.skipUnless(os.environ.get("DINOV3_TEST_REPO"),"Set DINOV3_TEST_REPO to pinned upstream")
class TestUpstream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0,os.environ["DINOV3_TEST_REPO"])
        from dinov3.models.vision_transformer import DinoVisionTransformer
        from dinov3.eval.text.vision_tower import VisionTower
        from dinov3.eval.text.text_transformer import TextTransformer
        from dinov3.eval.text.text_tower import TextTower
        cls.Backbone=DinoVisionTransformer
        cls.VisionTower=VisionTower
        cls.TextTransformer=TextTransformer
        cls.TextTower=TextTower

    def make(self,tune):
        seed_everything(42)
        b=self.Backbone(img_size=32,patch_size=16,embed_dim=32,depth=4,num_heads=4,
                        n_storage_tokens=2,mask_k_bias=True,layerscale_init=1e-5,pos_embed_rope_dtype="fp32")
        b.init_weights()
        txt_backbone=self.TextTransformer(context_length=4,vocab_size=20,dim=32,num_heads=4,
                                          num_layers=1,ffn_ratio=2.,is_causal=True)
        txt=self.TextTower(txt_backbone,False,64,0,False,0.,"argmax",True)
        txt.init_weights()
        return DenseEncoder(b,txt,TinyTokenizer(),torch.tensor(2.3),tune_qv=tune,layers=(0,1,2,3))

    def test_real_raw_patch_api(self):
        enc=self.make(False)
        tower=self.VisionTower(enc.backbone,True,64,2,0.,True,True,1,"mean",False)
        tower.head.init_weights()
        tower.eval()
        im=torch.randint(0,256,(2,3,32,32),dtype=torch.uint8)
        raw,_,_=enc(im,32)
        with torch.no_grad(): _,projected,reference=tower.get_class_and_patch_tokens(enc.preprocess(im,32))
        torch.testing.assert_close(raw,reference,atol=0,rtol=0)
        self.assertGreater(float((projected-reference).abs().max()),0.)
        text=enc.text_features(["ship","road"])
        raw_text=enc.text_model(enc.tokenizer.tokenize(["a photo of a ship.","a photo of a road."]))[:,32:]
        torch.testing.assert_close(text,unit(raw_text),rtol=1e-6,atol=1e-7)

    def test_resume_and_real_qv(self):
        with TemporaryDirectory() as d:
            p=Path(d);data=TinyData();device=torch.device("cpu")
            def make():
                enc=self.make(True);torch.manual_seed(42)
                return TransferModel(enc,resolve("T05"),8,32)
            def args(out,stop=None,resume=False):
                out.mkdir(exist_ok=True)
                return SimpleNamespace(size=32,prompts=["a photo of a {}."],lr=.001,qv_lr=.0001,weight_decay=.01,
                    batch_size=2,epochs=2,warmup=0,seed=42,workers=0,save_every=1,output=out,
                    max_steps=stop,resume=resume,limit=5)
            meta={"test":True}
            a=make();train(args(p/"full"),a,data,meta,device)
            b=make();train(args(p/"resume",2),b,data,meta,device)
            b=make();train(args(p/"resume",None,True),b,data,meta,device)
            for n,p0 in a.state_dict().items(): torch.testing.assert_close(p0,b.state_dict()[n],rtol=0,atol=0,msg=n)
            self.assertTrue((p/"resume"/"final.pt").exists())
            self.assertEqual(len(b.encoder.qv_names),2)
            self.assertTrue(all(dict(b.encoder.named_parameters())[n].abs().sum()>0 for n in b.encoder.qv_names))

if __name__=="__main__":unittest.main()
