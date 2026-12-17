"""One treatment per run. Original dense extraction is preserved in the reference."""
import copy
import hashlib
import torch
from torch.nn import functional as F
import base  # initialize pinned legacy paths
from encoder import QVDelta
from multiview import train_collate
from nmodel import NModel
from core import cosine

OPTIONS = ("TS00","TS01","TS02","TS03","TS04","spread")


def photo(rgb, key):
    rng = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little") % 2**63)
    def rand():
        return torch.rand((), generator=rng).item()
    x = rgb.float()/255
    if rand()<.5:
        x = x*(.85+.3*rand())
    if rand()<.5:
        x = (x-.5)*(.85+.3*rand())+.5
    if rand()<.3:
        x = x.clamp(0,1).pow(.85+.3*rand())
    if rand()<.3:
        g = x.mean(0,keepdim=True)
        x = g+(x-g)*(.9+.2*rand())
    if rand()<.2:
        x = x+torch.randn(x.shape,generator=rng)*(.005+.015*rand())
    if rand()<.1 and min(x.shape[-2:])>1:
        k = torch.softmax(-torch.arange(-1,2).float().square()/(2*(.3+.5*rand())**2),0)
        x = F.conv2d(F.pad(x[None],(1,1,1,1),mode="reflect"),
                     torch.outer(k,k).expand(3,1,3,3),groups=3)[0]
    return x.clamp(0,1)*255


def collate(rows, *, treatment, seed, epoch, **opts):
    if treatment=="spread":
        return spread(rows,seed,epoch,opts)
    if treatment=="TS01":
        rows = [(photo(x,f"photo:{seed}:{epoch}:{sid}"),y,sid,p) for x,y,sid,p in rows]
    return train_collate(rows,seed=seed,epoch=epoch,**opts)


class Anchored(NModel):
    def encode(self,image,text):
        raw,layers,grid = self.encoder(image,self.size)
        with torch.no_grad():
            original = self.reference.get_intermediate_layers(
                self.encoder.preprocess(image,self.size),n=list(self.encoder.layers),norm=True)[-1].float()
        with torch.autocast(device_type=image.device.type,enabled=False):
            native = cosine(original,text.float())
            base,_ = self.head.adapter(raw,layers,False)
            z,_ = self.head.interaction(base,text.float(),grid)
            score = torch.lerp(z,native,self.head.anchor(z,native,grid))
        return dict(base=base,native=native,score=score,layers=layers,grid=grid,teacher=original)

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        return self


class Tunable(torch.nn.Module):
    def __init__(self, enc, treatment):
        super().__init__()
        self.inner = enc
        tail = list(enc.backbone.blocks)[-2:]
        for block in tail:
            if treatment=="TS02":
                block.attn.qkv = QVDelta(block.attn.qkv)
            else:
                block.requires_grad_(True)
        self.train(False)

    def train(self,mode=True):
        super().train(False)
        return self

    @property
    def scale(self):
        return self.inner.scale

    def text_features(self,*args):
        return self.inner.text_features(*args)

    def preprocess(self,*args):
        return self.inner.preprocess(*args)

    @property
    def layers(self):
        return self.inner.layers

    def forward(self,x,size):
        feats = self.inner.backbone.get_intermediate_layers(
            self.preprocess(x,size),n=list(self.layers),norm=True)
        feats = tuple(f.float() for f in feats)
        grid = (size//16,)*2
        if len(feats)!=4 or any(f.shape!=(len(x),grid[0]**2,self.inner.dim) for f in feats):
            raise ValueError("Bad visual features")
        return feats[-1],feats,grid


def adapt(model,treatment):
    if treatment in ("TS02","TS03"):
        if isinstance(model,Anchored):
            model.reference = copy.deepcopy(model.encoder.backbone).requires_grad_(False).eval()
        model.encoder = Tunable(model.encoder,treatment)
    return model


def visual(model):
    return {n:p for n,p in model.encoder.named_parameters() if p.requires_grad}


def optimizer(model,a):
    tail = list(visual(model).values())
    ids = set(map(id,tail))
    groups = [dict(params=[p for p in model.parameters() if p.requires_grad and id(p) not in ids],
                   peak=a.lr,lr=a.lr)]
    if tail:
        groups.append(dict(params=tail,peak=2e-6,lr=2e-6))
    return torch.optim.AdamW(groups,lr=a.lr,weight_decay=a.weight_decay)


def export(model):
    return dict(**model.export(),visual={k:p.detach() for k,p in visual(model).items()})


@torch.no_grad()
def restore(model,state):
    params = visual(model)
    saved = state.get("visual",{})
    if params.keys()!=saved.keys():
        raise ValueError("Visual parameter mismatch")
    for k,p in params.items():
        if p.shape!=saved[k].shape:
            raise ValueError(k)
        p.copy_(saved[k])
    model.restore(state)


def spread(rows,seed,epoch,opts):
    from crop_replay import draws,d4
    from multiview import normalized_box,resize_rgb,resize_label,patch_fractions
    if not 0<=epoch<5:
        raise ValueError("Five epochs only")
    data=train_collate(rows,seed=seed,epoch=epoch,**opts)
    for i,(x,y,sid,_) in enumerate(rows):
        h,w=y.shape
        r,f,s,boxes=list(draws(h,w,sid,seed))[epoch]
        a,b=boxes["strata"]
        v,u=((a,b),(w-b-s,a),(h-a-s,w-b-s),(b,h-a-s))[r]
        H,W=(w,h) if r%2 else (h,w)
        if f:
            u=W-u-s
        data["box"][i]=normalized_box(v,u,s,s,H,W)
        data["local_image"][i]=resize_rgb(d4(x[:,a:a+s,b:b+s],r,f),opts["size"])
        label=resize_label(d4(y[a:a+s,b:b+s],r,f),opts["size"])
        data["local_label"][i]=label
        if opts.get("alignment"):
            data["local_mass"][i]=patch_fractions(label,(opts["size"]//16,)*2,opts["classes"],opts["ignore"])
    return data
