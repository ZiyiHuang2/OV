"""CPU contracts for the new heads, exact native bypass and budget/resume."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import hashlib
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from next_core import ARMS, NextHead, cosine, map_grid
from next_model import NextModel
from text_bank import build_text_bank, PROMPTS
from encoder import DenseEncoder
from run_mseries import train, collate_train
from run_transfer import seed_everything

torch.set_num_threads(2)


class DummyBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, 3*dim)
    def forward(self, x):
        return x + self.attn.qkv(x).reshape(*x.shape[:-1], 3, x.shape[-1]).mean(-2)


class DummyBackbone(nn.Module):
    embed_dim = 32
    patch_size = 16
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(3, self.embed_dim)
        self.blocks = nn.ModuleList(DummyBlock(self.embed_dim) for _ in range(4))
    def get_intermediate_layers(self, x, n, norm=True):
        x = self.input(F.avg_pool2d(x, 16).flatten(2).transpose(1, 2))
        result = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in n:
                result.append(F.layer_norm(x, (self.embed_dim,)) if norm else x)
        return result


class DummyTokenizer:
    def tokenize(self, strings):
        return torch.tensor([list(hashlib.sha256(s.encode()).digest()) for s in strings]).float()


def encoder():
    return DenseEncoder(DummyBackbone(), nn.Linear(32, 64, bias=False), DummyTokenizer(),
                        torch.tensor(2.), layers=(0,1,2,3))


def features(k=4):
    g = torch.Generator().manual_seed(9)
    raw = torch.randn(2, 15, 32, generator=g)
    layers = tuple(torch.randn(raw.shape, generator=g) for _ in range(3)) + (raw,)
    t = torch.randn(k, 32, generator=g)
    p = torch.randn(k, 10, 32, generator=g)
    mask = torch.ones(k,10,dtype=torch.bool)
    return raw, layers, t, p, mask


def call(m, f):
    r,l,t,p,mask = f
    return m(r,l,t,(3,5),(17,23),torch.tensor(12.),prototypes=p,prototype_mask=mask)


class TestHeads(unittest.TestCase):
    def test_all_train_reorder_vary_vocab_and_reload(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.manual_seed(42)
                f = features()
                m = NextHead(arm, 32, rank=16)
                initial = call(m, f)["logits"]
                old = {n:p.detach().clone() for n,p in m.named_parameters()}
                opt = torch.optim.AdamW(m.parameters(), lr=.003)
                for _ in range(4):
                    opt.zero_grad(set_to_none=True)
                    result = call(m, f)["logits"]
                    loss = F.cross_entropy(result, torch.randint(4, (2,17,23)))
                    loss.backward()
                    for name, p in m.named_parameters():
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
                    opt.step()
                self.assertTrue(any(not torch.equal(old[n],p) for n,p in m.named_parameters()))
                m.eval()
                with torch.no_grad():
                    output = call(m, f)["logits"]
                    self.assertGreater((output-initial).abs().max(), 1e-5)
                    r,l,t,p,mask = f
                    order = torch.tensor([2,0,3,1])
                    perm = call(m, (r,l,t[order],p[order],mask[order]))["logits"]
                    torch.testing.assert_close(perm, output[:,order], atol=3e-5, rtol=4e-5)
                    for k in (1, 7, 35, 41):
                        q = call(m, features(k))["logits"]
                        self.assertEqual(q.shape, (2,k,17,23))
                        self.assertTrue(torch.isfinite(q).all())
                    other = NextHead(arm,32,rank=16)
                    other.load_state_dict(m.state_dict(), strict=True)
                    other.eval()
                    torch.testing.assert_close(call(other,f)["logits"],output,atol=0,rtol=0)

    def test_progressive_state_reaches_later_stages(self):
        m = NextHead("M02",32,rank=16)
        f = features()
        r,l,t,_,_ = f
        base,_ = m.adapter(r,l)
        native = cosine(r,t)
        v0,t0,_ = m.progressive(base,l,t,native)
        # Perturb the first stage state, not the inputs of later stages.
        handle = m.progressive.stages[0].register_forward_hook(
            lambda module, inputs, output: (output[0].roll(1,-1),output[1].roll(1,-1)))
        try:
            v1,t1,_ = m.progressive(base,l,t,native)
        finally:
            handle.remove()
        self.assertGreater((v1-v0).abs().max(),1e-3)
        self.assertGreater((t1-t0).abs().max(),1e-3)

    def test_highdim_inputs_and_last_upstage(self):
        m = NextHead("M04",32,rank=16)
        shapes = []
        h1 = m.high.embed.register_forward_pre_hook(lambda m, args: shapes.append(args[0].shape))
        h2 = m.high.out.register_forward_pre_hook(lambda m, args: shapes.append(args[0].shape))
        try:
            call(m,features())
        finally:
            h1.remove(); h2.remove()
        self.assertEqual(shapes[0][-1],22) # 2 scores + five sets of 4 correlations
        self.assertEqual(tuple(shapes[1][-3:]), (8,12,20)) # high-dim until 4x grid

    def test_prototype_mask_and_order(self):
        m = NextHead("M06",32,rank=16).eval()
        r,l,t,p,mask = features()
        mask[:, -2:] = False
        expected = call(m,(r,l,t,p,mask))["logits"]
        q = p.clone(); q[:, -2:] *= -100
        torch.testing.assert_close(call(m,(r,l,t,q,mask))["logits"],expected)
        torch.testing.assert_close(call(m,(r,l,t,p.flip(1),mask.flip(1)))["logits"],
                                   expected,atol=1e-6,rtol=1e-5)


class TestModel(unittest.TestCase):
    def test_text_bank(self):
        e = encoder()
        classes = ["building","water"]
        t,p,mask = build_text_bank(e,classes,descriptions={"building":["rectangular roof","urban buildings"]})
        self.assertEqual(p.shape,(2,12,32))
        self.assertEqual(mask.sum(1).tolist(), [12,10])
        torch.testing.assert_close(t,e.text_features(classes,PROMPTS),atol=1e-6,rtol=1e-5)
        self.assertEqual(len(PROMPTS),10)

    def test_frozen_native_after_tail_update(self):
        e = encoder()
        m = NextModel(e, "M05", rank=16, size=32, tune="tail-qv")
        bank = build_text_bank(e, ["water","road","car"])
        images = torch.randint(256,(2,3,32,32))
        initial = m(images,bank)
        ref = initial["native_logits"].detach().clone()
        original = {n:p.detach().clone() for n,p in e.named_parameters() if not p.requires_grad}
        opt = torch.optim.AdamW(m.parameters(), lr=.01)
        for _ in range(3):
            opt.zero_grad()
            loss = F.cross_entropy(m(images,bank)["logits"],torch.randint(3,(2,32,32)))
            loss.backward()
            opt.step()
        out=m(images,bank)
        torch.testing.assert_close(out["native_logits"],ref,atol=0,rtol=0)
        self.assertTrue(any(p.abs().max()>0 for p in e.parameters() if p.requires_grad))
        self.assertTrue(all(torch.equal(p,original[n]) for n,p in e.named_parameters() if not p.requires_grad))
        self.assertGreater((out["logits"]-initial["logits"]).abs().max(),1e-4)

    def test_anyup_interface_keeps_highdim_and_gradients(self):
        class MockUpsampler(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight=nn.Parameter(torch.ones(()))
                self.calls=[]
            def forward(self, guide, feat, output_size, q_chunk_size):
                self.calls.append((tuple(guide.shape),tuple(feat.shape),output_size))
                return F.interpolate(feat,output_size,mode="bilinear",align_corners=False)*self.weight
        e=encoder(); up=MockUpsampler()
        m=NextModel(e,"M04",rank=16,size=32,anyup=up)
        m.train()
        bank=build_text_bank(e,[str(i) for i in range(7)])
        img=torch.randint(256,(1,3,32,32))
        # Two class chunks; head features are not detached at the backend.
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out=m(img,bank)["logits"]
            F.cross_entropy(out,torch.randint(7,(1,32,32))).backward()
            opt.step()
        self.assertFalse(up.training)
        self.assertIsNone(up.weight.grad)
        self.assertEqual(up.calls[0][1],(4,32,2,2))
        self.assertEqual(up.calls[1][1],(3,32,2,2))
        self.assertEqual(up.calls[0][2],(8,8))
        self.assertTrue(m.head.high.embed.weight.grad.abs().max()>0)

    def test_fixed_update_budget_and_resume(self):
        class Toy:
            ignore=255
            def __len__(self): return 5
            def __getitem__(self,i):
                g=torch.Generator().manual_seed(i)
                return (torch.randint(256,(3,32+i,32),generator=g),
                        torch.randint(3,(32+i,32),generator=g),str(i),"")
        def run(out, first_stop):
            seed_everything(42)
            m=NextModel(encoder(),"M02",rank=16,size=32)
            bank=build_text_bank(m.encoder,["water","road","car"])
            args=SimpleNamespace(output=out, lr=.001, qv_lr=.00001, weight_decay=.01, seed=42,
                steps=4, max_steps=first_stop, batch_size=2, size=32,warmup=0,workers=0,
                save_every=2,resume=False)
            train(args,m,Toy(),bank,{"fixture":True},torch.device("cpu"))
            if first_stop:
                seed_everything(42)
                m=NextModel(encoder(),"M02",rank=16,size=32)
                bank=build_text_bank(m.encoder,["water","road","car"])
                args.resume=True; args.max_steps=None
                train(args,m,Toy(),bank,{"fixture":True},torch.device("cpu"))
            ckpt=torch.load(out/"final.pt",weights_only=True)
            self.assertEqual(ckpt["step"],4)
            self.assertEqual(ckpt["seen"],7)
            return ckpt["model"]["head"]
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"a",Path(d)/"b"; a.mkdir();b.mkdir()
            direct,resumed=run(a,None),run(b,2)
            for name, tensor in direct.items():
                torch.testing.assert_close(tensor,resumed[name],atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
