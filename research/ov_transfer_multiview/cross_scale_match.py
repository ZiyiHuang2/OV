"""Class-conditioned local-to-global correspondence with a zero-value null."""
import torch
from torch import nn
from torch.nn import functional as F

from core import unit, zero_linear, map_grid
from multiview import view_grid


class CrossScaleMatch(nn.Module):
    def __init__(self, dim, rank=64, class_chunk=8):
        super().__init__()
        self.qv, self.qt, self.key, self.value = [
            nn.Linear(dim,rank,bias=False) for _ in range(4)]
        self.out = zero_linear(rank,rank)
        self.null = nn.Parameter(torch.randn(rank)/rank**.5)
        self.null_bias = nn.Parameter(torch.zeros(()))
        self.class_chunk = class_chunk

    def forward(self, local, global_, text, local_grid, global_grid, box):
        b,n,_=local.shape
        gh,gw=global_grid
        center=view_grid(box,local_grid).reshape(b,n,1,2)
        offsets=torch.tensor([(x/gw,y/gh) for y in (-1,0,1) for x in (-1,0,1)],
                             device=local.device,dtype=torch.float32)
        coords=center+offsets[None,None]
        valid=((coords>=0)&(coords<=1)).all(-1)
        def sample(proj):
            return F.grid_sample(map_grid(proj(unit(global_)),global_grid),2*coords-1,
                                 padding_mode="border",align_corners=False).permute(0,2,3,1)
        keys=unit(sample(self.key))
        values=sample(self.value)
        qv=unit(self.qv(unit(local)))
        prior=valid.sum(-1,keepdim=True).clamp_min(1).float().log()
        text=unit(text)
        parts=[]
        for t in text.split(self.class_chunk):
            qt=unit(self.qt(t))
            q=unit(qv[:,:,None,:]+qt[None,None,:,:])
            score=6*torch.einsum("bnkr,bnsr->bnks",q,keys)-prior[:,:,None,:]
            score=score.masked_fill(~valid[:,:,None,:],-torch.inf)
            null=6*(q*unit(self.null)).sum(-1,keepdim=True)+self.null_bias
            weight=torch.cat((score,null),dim=-1).softmax(-1)[...,:-1]
            ev=torch.einsum("bnks,bnsr->bnkr",weight,values)
            # Signed cosine-unit residual; exact zero at initialization or no evidence.
            # No class IDs, fixed vocabulary parameters, or unconditional output bias.
            parts.append(torch.tanh((self.out(ev)*qt[None,None,:,:]).sum(-1)))
        return torch.cat(parts,dim=-1)
