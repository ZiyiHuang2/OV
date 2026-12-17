import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import train, strategy, engine
from test_next import MockTextEncoder, manifest, cfg, batch, CPU, legacy
from knowledge import paired
from encoder import DenseEncoder

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=nn.Module()
        self.attn.qkv=nn.Linear(32,96)
        self.ff=nn.Linear(32,32)

    def forward(self,x):
        q,k,v=self.attn.qkv(x).chunk(3,-1)
        return x+self.ff(q+k+v)

class Vision(nn.Module):
    embed_dim=32
    patch_size=16
    def __init__(self):
        super().__init__()
        self.patch=nn.Conv2d(3,32,16,16)
        self.blocks=nn.ModuleList(Block() for _ in range(4))

    def get_intermediate_layers(self,x,n,norm):
        x=self.patch(x).flatten(2).transpose(1,2)
        out=[]
        for block in self.blocks:
            x=block(x)
            out.append(x)
        return out

class Toy(DenseEncoder):
    text_features=MockTextEncoder.text_features

def encoder(*args,**kw):
    torch.manual_seed(25)
    return Toy(Vision(),nn.Identity(),None,torch.tensor(2.),layers=(0,1,2,3))

class Tests(unittest.TestCase):
    def test_aug(self):
        x=torch.rand(3,99,120)*255
        rows=[(x,x[0].long(),"a","")]
        def make(ts):
            return strategy.collate(rows,treatment=ts,size=64,classes=5,ignore=255,seed=42,epoch=1)
        a,b,c=map(make,["TS00","TS01","TS01"])
        for k in ("box","local_label","global_label"):
            self.assertTrue(torch.equal(a[k],b[k]))
        self.assertTrue(torch.equal(b["local_image"],c["local_image"]))
        self.assertFalse(torch.equal(a["global_image"],b["global_image"]))

    @patch.object(legacy,"load_encoder",encoder)
    def test_transfer(self):
        for arm in ["K0","K1","E00","XQ-R"]:
            for ts in strategy.OPTIONS:
                a=cfg()
                a.dinov3_repo=a.backbone=a.head=a.bpe=a.hashes=None
                a.treatment=ts
                a.lr=.0002
                a.weight_decay=.01
                model=engine.build(a,CPU,arm,8,64)
                model.train()
                m=batch()
                t=model.encoder.text_features(list("abcde"),[])
                opt=strategy.optimizer(model,a)
                before={k:p.clone() for k,p in strategy.visual(model).items()}
                z=model.encode(m["global_image"],t)
                if arm=="K0" and ts=="TS04":
                    gl,fl,states=paired(model,m,t)
                    ce=nn.CrossEntropyLoss(ignore_index=255)
                    expected=.5*ce(gl,m["global_label"])+.4*ce(fl,m["local_label"])+.1*ce(states[1]["local_logits"],m["local_label"])
                stats=engine.optimize(model,m,t,255,t if arm=="K1" else None,a,opt,CPU,0)
                if arm=="K0" and ts=="TS04":
                    self.assertAlmostEqual(stats["seg"],expected.item(),places=5)
                if ts in ("TS02","TS03"):
                    self.assertTrue(any(not torch.equal(before[k],p) for k,p in strategy.visual(model).items()))
                    self.assertTrue(all(k.startswith(("inner.backbone.blocks.2.","inner.backbone.blocks.3.")) for k in before))
                    if arm.startswith("K"):
                        self.assertTrue(torch.equal(z["native"],model.encode(m["global_image"],t)["native"]))
                else:
                    self.assertFalse(before)

    @patch.object(legacy,"load_encoder",encoder)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            common=["--source-manifest",str(manifest(root,"src",3,1)),"--source-name","toy",
                    "--device","cpu","--precision","fp32","--workers","0","--size","64",
                    "--rank","8","--batch-size","2","--microbatch-size","1","--epochs","2",
                    "--queries","3","--val-mode","whole","--mode","whole","--dinov3-repo",tmp]
            for n in ("backbone","head","bpe"):
                common += ["--"+n,tmp,"--"+n+"-sha256","1"*64]
            tgt=manifest(root,"tgt",1,1)
            for ts in ("TS02","TS03"):
                a=root/ts
                b=root/(ts+"resume")
                def run(path,*extra):
                    train.main(["train",*common,"--output",str(path),"--arm","K0","--treatment",ts,"--save-trajectory",*extra])
                run(a)
                run(b,"--max-steps","1")
                run(b,"--resume")
                def last(p):
                    return torch.load(p/"latest.pt",weights_only=True)
                left,right=last(a),last(b)
                for name in ("visual","head"):
                    for k,p in left["model"][name].items():
                        self.assertTrue(torch.equal(p,right["model"][name][k]))
                self.assertAlmostEqual(right["optimizer"]["param_groups"][1]["lr"],2e-7)
                train.main(["eval",*common,"--manifest",str(tgt),"--dataset-name","tgt","--trajectory",
                            "--checkpoint",str(a/"trajectory-1.pt"),"--output",str(a/"dev")])

    def test_spread(self):
        from crop_replay import draws,d4
        y=torch.arange(64*111).view(64,111)
        rows=[(y.float().expand(3,-1,-1),y,"a","")]
        modes=set()
        for seed in range(8):
            for epoch,(r,f,s,boxes) in enumerate(draws(64,111,"a",seed)):
                modes.add((r,f))
                data=strategy.collate(rows,treatment="spread",size=32,classes=5,ignore=255,seed=seed,epoch=epoch)
                a,b=boxes["strata"]
                self.assertTrue(torch.equal(data["local_label"][0],d4(y[a:a+s,b:b+s],r,f)))
                grid=d4(y,r,f)
                i,j,k,l=(data["box"][0]*torch.tensor(list(grid.shape)*2)).round().int()
                self.assertTrue(torch.equal(grid[i:k,j:l],data["local_label"][0]))
        self.assertEqual(len(modes),8)
