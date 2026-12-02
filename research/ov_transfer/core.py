"""Class-count-independent feature interaction, region evidence and cost aggregation.

Inputs: native raw DINO.txt-aligned patch tokens [B,N,D]; same-grid intermediate
backbone tokens; text [K,D]. All token grids are row-major. No target annotations
enter forward. Historical GuidedDecoder is reused unchanged.
"""
from pathlib import Path
import sys
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clip_dinov3"))
from combination_core import GuidedDecoder, LinearClassMix, map_grid  # noqa: E402


def seeded(factory,offset):
    """Identity of shared optional blocks does not depend on other enabled blocks."""
    seed=torch.initial_seed()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed((seed+offset)%(2**63-1))
        return factory()


def zero_linear(in_dim, out_dim):
    layer = nn.Linear(in_dim, out_dim, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


def zero_conv(in_dim, out_dim):
    layer = nn.Conv2d(in_dim, out_dim, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)


def shared_text(text, batch):
    return text[None].expand(batch, -1, -1) if text.ndim == 2 else text


def cosine(v, t):
    return torch.einsum("bnd,bkd->bnk", unit(v), unit(shared_text(t, len(v))))


class LayerAdapter(nn.Module):
    """Identity-preserving multi-layer residual, using one shared output map."""
    def __init__(self, dim, count, rank):
        super().__init__()
        self.projections = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, rank), nn.GELU())
                                         for _ in range(count))
        self.prior = nn.Parameter(torch.zeros(count))
        self.up = nn.Sequential(nn.Linear(rank,dim),nn.GELU(),zero_linear(dim,dim))

    def forward(self, raw, layers, per_layer=False):
        if len(layers) != len(self.projections):
            raise ValueError("Layer count mismatch")
        raw = unit(raw)
        z = [p(x) for p, x in zip(self.projections, layers)]
        weights = self.prior.softmax(0)
        base = raw + self.up(sum(w*x for w,x in zip(weights,z)))
        return base, tuple(raw+self.up(x) for x in z) if per_layer else ()


class VisualToText(nn.Module):
    """Each class independently reads current-image evidence with an explicit null."""
    def __init__(self, dim, rank):
        super().__init__()
        self.q = nn.Linear(dim, rank, bias=False)
        self.k = nn.Linear(dim, rank, bias=False)
        self.v = nn.Linear(dim, rank, bias=False)
        self.null = nn.Parameter(torch.randn(rank) / math.sqrt(rank))
        self.null_bias = nn.Parameter(torch.zeros(()))
        self.up = zero_linear(rank, dim)

    def forward(self, visual, text, memory=None):
        text = shared_text(text, len(visual))
        patch_count=visual.shape[1]
        if memory is not None:
            region_tokens, region_valid = memory
            visual = torch.cat((visual,region_tokens),1)
            valid = torch.cat((torch.ones((len(visual),visual.shape[1]-region_valid.shape[1]),
                                          device=visual.device,dtype=torch.bool),region_valid),1)
        else:
            valid = torch.ones(visual.shape[:2],device=visual.device,dtype=torch.bool)
        q, k = unit(self.q(unit(text))), unit(self.k(unit(visual)))
        scores = 10 * torch.einsum("bkr,bnr->bkn", q, k)
        # Equal prior mass per evidence bank: proposal count/resolution alone
        # should not overwhelm the null option. Null value is zero.
        patch_scores=scores[:,:,:patch_count]-math.log(patch_count)
        if memory is not None:
            region_scores=scores[:,:,patch_count:]-region_valid.sum(-1).clamp_min(1).float().log()[:,None,None]
            scores=torch.cat((patch_scores,region_scores),-1)
        else:
            scores=patch_scores
        null = 10*(q*unit(self.null)).sum(-1, keepdim=True)+self.null_bias
        scores = scores.masked_fill(~valid[:,None],float("-inf"))
        w = torch.cat((scores,null),-1).softmax(-1)[...,:-1]
        evidence = w @ self.v(unit(visual))
        return unit(text+self.up(evidence))


class TextToVisual(nn.Module):
    """Class-conditioned local feature update with exact low-rank cosine readout.

    Each (patch,class) reads a 3x3 neighborhood; no [B,N,K,D] allocation.
    Class chunks bound intermediate size. Norm of v+W h is computed in rank
    space, not approximated by a dot-product-only update.
    """
    def __init__(self, dim, rank, chunk=8):
        super().__init__()
        self.qv = nn.Linear(dim, rank, bias=False)
        self.qt = nn.Linear(dim, rank, bias=False)
        self.k = nn.Linear(dim, rank, bias=False)
        self.val = nn.Linear(dim, rank, bias=False)
        self.channel = nn.Linear(dim, rank)
        self.up = zero_linear(rank, dim)
        self.chunk = chunk

    def forward(self, visual, text, grid):
        v = unit(visual)
        text = unit(shared_text(text, len(v)))
        b,n,d = v.shape
        r = self.qv.out_features
        def neighborhoods(x):
            return F.unfold(map_grid(x,grid),3,padding=1).reshape(b,r,9,n).permute(0,3,2,1)
        keys = neighborhoods(unit(self.k(v)))
        vals = neighborhoods(self.val(v))
        valid = F.unfold(v.new_ones((1,1,*grid)),3,padding=1).transpose(1,2).bool()
        qv = unit(self.qv(v))
        # Gram matrix gives exact ||v+W h|| without materializing full features.
        W = self.up.weight
        gram = W.T @ W
        vW = v @ W
        out = []
        for start in range(0,text.shape[1],self.chunk):
            t = text[:,start:start+self.chunk]
            qt = unit(self.qt(t))
            q = unit(qv[:,:,None,:]+qt[:,None,:,:])
            attention = 6*torch.einsum("bnkr,bnsr->bnks",q,keys)
            attention = attention.masked_fill(~valid[:,:,None,:],float("-inf")).softmax(-1)
            h = torch.einsum("bnks,bnsr->bnkr",attention,vals)*self.channel(t).sigmoid()[:,None]
            numerator = torch.einsum("bnd,bkd->bnk",v,t)+torch.einsum("bnkr,bkr->bnk",h,t@W)
            den2 = v.square().sum(-1,keepdim=True)+2*torch.einsum("bnkr,bnr->bnk",h,vW)
            den2 = den2+torch.einsum("bnkr,rs,bnks->bnk",h,gram,h)
            out.append(numerator/den2.clamp_min(1e-12).sqrt())
        return torch.cat(out,-1)


class Interaction(nn.Module):
    def __init__(self, dim, rank, mode):
        super().__init__()
        self.to_text = seeded(lambda:VisualToText(dim,rank),101) if mode in ("visual_to_text","both") else None
        self.to_visual = seeded(lambda:TextToVisual(dim,rank),102) if mode in ("text_to_visual","both") else None

    def forward(self, v,t,grid,memory=None):
        t = self.to_text(v,t,memory) if self.to_text is not None else t
        score = self.to_visual(v,t,grid) if self.to_visual is not None else cosine(v,t)
        return score,t


class EvidenceGate(nn.Module):
    """Class-shared spatial evidence fusion; independently embed each score map."""
    def __init__(self):
        super().__init__()
        self.left = nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.GroupNorm(1,8),nn.GELU())
        self.right = nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.GroupNorm(1,8),nn.GELU())
        self.mix = nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.GELU(),zero_conv(16,1))

    def forward(self,a,b,grid):
        B,N,K = a.shape
        def enc(x): return map_grid(x,grid).reshape(B*K,1,*grid)
        logits = self.mix(torch.cat((self.left(enc(a)),self.right(enc(b))),1))
        return logits.reshape(B,K,N).transpose(1,2).sigmoid()


class DynamicLayers(nn.Module):
    """F05-inspired independent spatial embedding, with shared per-level scorer."""
    def __init__(self,dim,rank):
        super().__init__()
        self.visual = nn.Linear(dim,rank,bias=False)
        self.text = nn.Linear(dim,rank,bias=False)
        self.embed = nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU(),
                                   nn.Conv2d(16,16,3,padding=1),nn.GELU(),zero_conv(16,1))

    def forward(self, scores, native, prior, grid, layers, text):
        B,N,K = native.shape
        raw = map_grid(native,grid).reshape(B*K,1,*grid)
        context = []
        t=unit(self.text(unit(text)))
        for score,visual in zip(scores,layers):
            x = map_grid(score,grid).reshape(B*K,1,*grid)
            v=self.visual(unit(visual))
            neighborhood=F.avg_pool2d(map_grid(v,grid),3,1,1,count_include_pad=False).flatten(2).transpose(1,2)
            direct=map_grid(unit(v)@t.T,grid).reshape(B*K,1,*grid)
            local=map_grid(unit(neighborhood)@t.T,grid).reshape(B*K,1,*grid)
            context.append(self.embed(torch.cat((x,raw,direct,local),1)).reshape(B,K,N).transpose(1,2))
        logits = torch.stack(context,0)+prior[:,None,None,None]
        return (logits.softmax(0)*torch.stack(scores,0)).sum(0)


def partitions(features, grid, thresholds=(.55,.75,.90)):
    """Full partitions at several DINO edge thresholds; every patch belongs to one
    connected component per threshold. No largest-first truncation or GT."""
    h,w = grid
    ix = np.arange(h*w).reshape(h,w)
    start = np.r_[ix[:,:-1].ravel(),ix[:-1,:].ravel()]
    end = np.r_[ix[:,1:].ravel(),ix[1:,:].ravel()]
    arr = unit(features.detach()).cpu().numpy()
    for v in arr:
        affinity = (v[start]*v[end]).sum(-1)
        result = []
        for threshold in thresholds:
            keep = affinity>=threshold
            graph = csr_matrix((np.ones(keep.sum()),(start[keep],end[keep])),shape=(h*w,h*w))
            _, ids = connected_components(graph,directed=False)
            result.append(torch.as_tensor(ids,device=features.device,dtype=torch.long))
        yield result


class RegionEvidence(nn.Module):
    """Multi-scale class-agnostic region pooling; patch path is always available."""
    def __init__(self):
        super().__init__()
        self.gate = EvidenceGate()
        self.strength = nn.Parameter(torch.zeros(()))

    def collect(self,visual,geometry,grid):
        """Create variable-size region memories plus patch-to-region mappings."""
        records=[]
        for i,group in enumerate(partitions(geometry,grid)):
            pooled=[]
            v=visual[i]
            for ids in group:
                count=int(ids.max())+1
                sums=v.new_zeros(count,v.shape[-1]).index_add(0,ids,v)
                counts=torch.bincount(ids,minlength=count).to(v.dtype)
                pooled.append((sums/counts[:,None],ids))
            records.append(pooled)
        tokens=[torch.cat([p for p,_ in record]) for record in records]
        max_count=max(len(t) for t in tokens)
        memory=torch.stack([F.pad(t,(0,0,0,max_count-len(t))) for t in tokens])
        valid=torch.arange(max_count,device=visual.device)[None]<torch.tensor([len(t) for t in tokens],device=visual.device)[:,None]
        return records,(memory,valid)

    def forward(self, records, text, patch, grid):
        text=unit(shared_text(text,len(patch)))
        result=[]
        for i,group in enumerate(records):
            scores=[(unit(pooled)@text[i].T)[ids] for pooled,ids in group]
            result.append(torch.stack(scores).mean(0))
        region=torch.stack(result)
        return patch+self.strength.tanh()*self.gate(patch,region,grid)*(region-patch)


class SpatialCost(nn.Module):
    """Local window attention on per-class costs with image guidance."""
    def __init__(self, width, guide_dim, window=6):
        super().__init__()
        self.window = window
        self.guide = nn.Linear(guide_dim,width)
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width,4,batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))

    def forward(self, x, guide, grid):
        B,N,K,D = x.shape
        H,W = grid
        ws = self.window
        ph,pw = (-H)%ws,(-W)%ws
        hh,ww=H+ph,W+pw
        def window(z):
            return F.pad(z,(0,0,0,pw,0,ph)).reshape(B*K,hh//ws,ws,ww//ws,ws,D).permute(0,1,3,2,4,5).reshape(-1,ws*ws,D)
        v = x.permute(0,2,1,3).reshape(B*K,H,W,D)
        g = self.guide(guide).reshape(B,H,W,D)
        g = g[:,None].expand(-1,K,-1,-1,-1).reshape(B*K,H,W,D)
        vwin,gwin=window(v),window(g)
        valid = F.pad(torch.ones((H,W),dtype=torch.bool,device=x.device),(0,pw,0,ph))
        valid=valid.reshape(hh//ws,ws,ww//ws,ws).permute(0,2,1,3).reshape(-1,ws*ws).repeat(B*K,1)
        q=self.norm(vwin+gwin)
        delta,_=self.attn(q,q,self.norm(vwin),key_padding_mask=~valid,need_weights=False)
        y=vwin+delta
        y=y+self.ffn(y)
        y=y.reshape(B*K,hh//ws,ww//ws,ws,ws,D).permute(0,1,3,2,4,5).reshape(B*K,hh,ww,D)
        return y[:,:H,:W].reshape(B,K,N,D).permute(0,2,1,3)


class CostAggregation(nn.Module):
    """Same spatial/class operators and fusion in both arms; only class input differs."""
    def __init__(self, dim, mode, width=32):
        super().__init__()
        self.mode=mode
        self.embed=nn.Linear(2,width)
        self.spatial=SpatialCost(width,dim)
        self.classes=LinearClassMix(width,dim)
        self.gate=nn.Linear(width*2,1)
        self.out=zero_linear(width,1)

    def forward(self, score, native, text, guide, grid):
        B,N,K=score.shape
        x=self.embed(torch.stack((score,native),-1))
        a=self.spatial(x,guide,grid)
        inp=a if self.mode=="serial" else x
        maps=inp.permute(0,2,3,1).reshape(B*K,-1,*grid)
        c=self.classes(maps,text,B).reshape(B,K,-1,N).permute(0,3,1,2)
        w=self.gate(torch.cat((a,c),-1)).sigmoid()
        return score+self.out(torch.lerp(a,c,w)).squeeze(-1)


class TransferHead(nn.Module):
    """Unified A/B/C/T experiment head; shared baseline constructor first."""
    def __init__(self, variant, dim, layer_count=4, rank=64):
        super().__init__()
        self.variant=variant
        self.adapter=LayerAdapter(dim,layer_count,2*rank)
        self.decoder=GuidedDecoder(dim,0,dim)
        self.interaction=Interaction(dim,rank,variant.interaction)
        self.dynamic=seeded(lambda:DynamicLayers(dim,rank),103) if variant.layer_match=="dynamic" else None
        self.anchor=seeded(EvidenceGate,104) if variant.anchor else None
        self.region=seeded(RegionEvidence,105) if variant.region else None
        self.aggregation=seeded(lambda:CostAggregation(dim,variant.aggregation),106) if variant.aggregation!="none" else None

    def forward(self, raw,layers,text,grid,output_size,scale):
        if raw.ndim!=3 or raw.shape[1]!=grid[0]*grid[1] or text.ndim!=2 or text.shape[-1]!=raw.shape[-1]:
            raise ValueError("Unexpected feature or text shape")
        if len(layers)<3 or any(x.shape!=raw.shape for x in layers):
            raise ValueError("Intermediate features must be same-grid raw tokens")
        if len(text)==0:
            raise ValueError("Vocabulary cannot be empty")
        native=cosine(raw,text)
        base, per_layer=self.adapter(raw,layers,self.variant.layer_match!="single")
        records,memory=self.region.collect(base,raw,grid) if self.region is not None else (None,None)
        if per_layer:
            scored=[self.interaction(v,text,grid,memory) for v in per_layer]
            scores,queries=zip(*scored)
            weights=self.adapter.prior.softmax(0)
            region_text=unit(sum(w*t for w,t in zip(weights,queries)))
            if self.dynamic is not None:
                score=self.dynamic(scores,native,self.adapter.prior,grid,layers,text)
            else:
                score=sum(w*s for w,s in zip(weights,scores))
        else:
            score,region_text=self.interaction(base,text,grid,memory)
        # Aux alignment sees the common task-adapted features before interaction,
        # not oracle labels in forward or image-conditioned text queries.
        alignment_score=scale*cosine(base,text)
        if self.region is not None:
            score=self.region(records,region_text,score,grid)
        if self.anchor is not None:
            score=torch.lerp(score,native,self.anchor(score,native,grid))
        if self.aggregation is not None:
            score=self.aggregation(score,native,text,base,grid)
        coarse=scale*score
        reference=scale*native
        guides=((None,layers[-2]),(None,layers[-3]))
        delta=self.decoder(coarse,reference,text,guides,grid)
        resize=lambda x:F.interpolate(x,output_size,mode="bilinear",align_corners=False)
        return {"logits":resize(map_grid(coarse,grid))+resize(delta),
                "coarse_logits":map_grid(coarse,grid),"native_logits":map_grid(reference,grid),
                "alignment_score":alignment_score,"alignment_visual":base}
