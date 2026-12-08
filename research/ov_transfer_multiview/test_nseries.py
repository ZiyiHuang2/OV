import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from nmodel import NModel, ARMS
from core import TransferHead
from configs import resolve
from multiview import normalized_box,view_grid,pull_global,train_collate,patch_fractions,infer_multiview
from alignment import alignment_loss
from run_nseries import optimize_batch

torch.set_num_threads(2)


class FakeEncoder(nn.Module):
    def __init__(self,dim=32):
        super().__init__()
        self.dim=dim
        self.register_buffer("scale",torch.tensor(8.))
        self.register_buffer("proj",torch.randn(3,dim))
        self.calls=0

    def forward(self,im,size):
        self.calls+=1
        grid=(size//16,)*2
        feat=F.adaptive_avg_pool2d(im.float()/255,grid).flatten(2).transpose(1,2)@self.proj
        features=tuple(feat+i*.15 for i in range(4))
        return features[-1],features,grid

    def train(self,mode=True):
        return super().train(False)


def models(size=64,dim=32,rank=8):
    torch.manual_seed(42)
    enc=FakeEncoder(dim)
    result={}
    for arm in ARMS:
        torch.manual_seed(7)
        result[arm]=NModel(copy.deepcopy(enc),arm,size,rank)
    return result


def pair():
    torch.manual_seed(11)
    g=torch.rand(2,3,64,64)*255
    l=torch.rand(2,3,64,64)*255
    text=F.normalize(torch.randn(5,32),dim=-1)
    box=torch.stack((normalized_box(0,5,20,20,40,60),normalized_box(12,2,20,20,48,61)))
    return g,l,text,box


class TestN(unittest.TestCase):
    def test_exact_a04_reuse(self):
        m=models()["N00"]
        g,_,t,_=pair()
        # Nonzero decoder/adapter, not merely zero-initialized identity.
        with torch.no_grad():
            m.head.adapter.up[-1].weight.normal_(0,.03)
            m.head.decoder.out.weight.normal_(0,.03)
        raw,layers,grid=m.encoder(g,64)
        old=m.head(raw,layers,t,grid,(64,64),m.encoder.scale)["logits"]
        new=m.decode(m.encode(g,t),t,(64,64))
        torch.testing.assert_close(old,new,rtol=0,atol=0)

    def test_four_arm_identity(self):
        ms=models()
        args=pair()
        expected=ms["N00"](*args)["fused_logits"]
        for k in ("N01","N02","N03"):
            v=ms[k](*args)["fused_logits"]
            torch.testing.assert_close(v,expected,rtol=0,atol=0)
        self.assertEqual(set(ms["N00"].state_dict()),set(ms["N02"].state_dict()))
        self.assertEqual(set(ms["N01"].state_dict()),set(ms["N03"].state_dict()))

    def test_class_permutation_and_new_vocab(self):
        m=models()["N03"];g,l,t,box=pair()
        with torch.no_grad():
            m.cross.out.weight.normal_(0,.1)
            m.head.decoder.out.weight.normal_(0,.1)
        full=m(g,l,t,box)["fused_logits"]
        perm=torch.tensor([2,0,4,1,3])
        torch.testing.assert_close(m(g,l,t[perm],box)["fused_logits"],full[:,perm],rtol=1e-5,atol=2e-6)
        new_t=F.normalize(torch.randn(9,32),dim=-1)
        self.assertEqual(m(g,l,new_t,box)["fused_logits"].shape,(2,9,64,64))

    def test_coordinate_exact_crop(self):
        h,w=30,46
        x=torch.arange(w,dtype=torch.float32).expand(h,w)
        y=torch.arange(h,dtype=torch.float32)[:,None].expand(h,w)
        ramp=torch.stack((x,y))[None]
        box=normalized_box(7,13,15,17,h,w)[None]
        pulled=pull_global(ramp,box,(15,17))
        torch.testing.assert_close(pulled,ramp[:,:,7:22,13:30],atol=5e-6,rtol=1e-6)
        self.assertEqual(view_grid(box,(3,5)).shape,(1,3,5,2))

    def test_source_crop_and_worker_determinism(self):
        im=torch.arange(3*36*56,dtype=torch.float32).reshape(3,36,56)
        label=torch.arange(36)[:,None].expand(36,56)%3
        kw=dict(size=64,classes=3,ignore=255,seed=3,epoch=1,augment="d4",alignment=True)
        row=[(im,label,"sample","")]
        a=train_collate(row,**kw);b=train_collate(row,**kw)
        for key in a:
            if isinstance(a[key],torch.Tensor):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        self.assertLess(float(a["box"][0,2]-a["box"][0,0]),1.)
        self.assertLess(float(a["box"][0,3]-a["box"][0,1]),1.)
        # Unknown half-patch is included in occupancy denominator.
        lab=torch.tensor([[1,255],[1,255]])
        self.assertEqual(float(patch_fractions(lab,(1,1),3,255)[0,1]),.5)

    def test_alignment_grad_and_multiple_positives(self):
        m=models()["N02"];g,l,t,box=pair()
        out=m(g,l,t,box)
        mass=torch.zeros(2,16,5);mass[:,:8,0]=1;mass[:,8:,1]=1
        t=t.requires_grad_()
        loss,info=alignment_loss(out["global_visual"],out["local_visual"],mass,mass,t,m.encoder.scale)
        self.assertEqual(info["paired_classes"],4)
        self.assertEqual(info["prototypes"],8)
        loss.backward()
        self.assertGreater(float(m.head.adapter.up[-1].weight.grad.abs().sum()),0.)
        self.assertIsNone(t.grad)
        # Same-class-only positives must not turn into a reverse negative.
        one=mass.clone();one[:,:,1]=0
        loss,info=alignment_loss(out["global_visual"],out["local_visual"],one,one,t,m.encoder.scale)
        self.assertEqual(float(info["reverse"]),0.)
        self.assertTrue(torch.isfinite(loss))

    def test_alignment_empty(self):
        g=torch.randn(1,4,8,requires_grad=True)
        l=torch.randn(1,4,8,requires_grad=True)
        mass=torch.zeros(1,4,3)
        aux,info=alignment_loss(g,l,mass,mass,torch.randn(3,8),torch.tensor(8.))
        self.assertEqual(float(aux),0.)
        aux.backward()
        self.assertTrue(torch.isfinite(g.grad).all())

    def test_cross_grad_and_checkpoint(self):
        m=models()["N03"];g,l,t,box=pair()
        val=m(g,l,t,box)["fused_logits"].square().mean();val.backward()
        self.assertGreater(float(m.cross.out.weight.grad.abs().sum()),0.)
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        opt.step()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"state.pt";torch.save({"model":m.export(),"optimizer":opt.state_dict()},p)
            loaded=torch.load(p,weights_only=True)
            fresh=models()["N03"];fresh.restore(loaded["model"])
            opt2=torch.optim.AdamW(fresh.parameters(),lr=.001);opt2.load_state_dict(loaded["optimizer"])
            torch.testing.assert_close(fresh(g,l,t,box)["fused_logits"],m(g,l,t,box)["fused_logits"],rtol=0,atol=0)
            for model,optimizer in ((m,opt),(fresh,opt2)):
                optimizer.zero_grad()
                model(g,l,t,box)["fused_logits"].square().mean().backward()
                optimizer.step()
            for p1,p2 in zip(m.parameters(),fresh.parameters()):
                torch.testing.assert_close(p1,p2,rtol=0,atol=0)

    def test_inference_rotation_and_global_reuse(self):
        m=models()["N01"];t=pair()[2];image=torch.rand(1,3,27,43)*255
        out=infer_multiview(m,image,t,rotations=(0,90),max_window=16,max_stride=8)
        self.assertEqual(out.shape,(1,5,27,43))
        self.assertTrue(torch.isfinite(out).all())
        # Every rotation independently uses exactly one global encoding.
        from multiview import window_geometry
        from inference import starts
        side,stride=window_geometry(27,43,.5,16,8)
        self.assertEqual(m.encoder.calls,2*(1+len(starts(27,side,stride))*len(starts(43,side,stride))))

    def test_microbatch_equivalence(self):
        ms=models();m=ms["N03"];n=copy.deepcopy(m)
        batch=train_collate([(torch.rand(3,80,92)*255,
             (torch.arange(80)[:,None].expand(80,92)//20)%5,f"t{i}","") for i in range(2)],
             size=64,classes=5,ignore=255,seed=42,epoch=0,alignment=True)
        text=pair()[2]
        opt1=torch.optim.SGD(m.parameters(),lr=.001);opt2=torch.optim.SGD(n.parameters(),lr=.001)
        for model,opt,mb in ((m,opt1,2),(n,opt2,1)):
            a=SimpleNamespace(microbatch_size=mb,precision="fp32",purity=.5,lambda_align=.1)
            optimize_batch(model,batch,text,255,torch.ones(5,dtype=torch.bool),a,opt,torch.device("cpu"))
        for p,q in zip(m.parameters(),n.parameters()):
            torch.testing.assert_close(p,q,atol=3e-6,rtol=2e-5)


if __name__=="__main__":
    unittest.main(verbosity=2)
