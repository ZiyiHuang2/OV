"""Source-only, ignore-aware supervised objectives for T arms."""
import torch
from torch.nn import functional as F
from core import unit
from combination_core import pool_regions

ONE_WAY_WEIGHT = .1

def patch_histogram(logits,labels,grid,ignore):
    b,n,k=logits.shape
    h,w=labels.shape[-2:]
    gh,gw=grid
    bins=((torch.arange(h,device=labels.device)[:,None]*gh//h)*gw
          +torch.arange(w,device=labels.device)[None,:]*gw//w)
    offset=(torch.arange(b,device=labels.device)[:,None,None]*n+bins)*k
    valid=labels!=ignore
    counts=torch.bincount((offset+labels)[valid],minlength=b*n*k).reshape(b,n,k).to(logits.dtype)
    mass=counts.sum(-1,keepdim=True)
    used=(mass>0).sum()
    target=counts/mass.clamp_min(1)
    return -(target*logits.log_softmax(-1)).sum()/used.clamp_min(1),int(used)

def objective(result,labels,text,grid,scale,ignore,mode):
    logits=result["logits"]
    valid=labels!=ignore
    if not valid.any():
        raise ValueError("No labeled pixels in training batch")
    if mode=="bce":
        # Compute only explicitly labeled pixels. Unknown pixels are never negatives.
        vectors=logits.permute(0,2,3,1)[valid]
        labels_one=F.one_hot(labels[valid],num_classes=len(text)).to(vectors.dtype)
        seg=F.binary_cross_entropy_with_logits(vectors,labels_one)
    else:
        seg=F.cross_entropy(logits,labels,ignore_index=ignore)
    zero=seg.new_zeros(())
    row=reverse=zero
    count=0
    if mode=="patch":
        row,count=patch_histogram(result["alignment_score"],labels,grid,ignore)
    elif mode in ("region","region_both","class_both"):
        regions,ids=pool_regions(result["alignment_visual"],labels,grid,len(text),ignore,
                                 "class" if mode=="class_both" else "component")
        count=len(ids)
        if count:
            scores=scale*(unit(regions)@unit(text).T)
            row=F.cross_entropy(scores,ids)
            if mode!="region":
                present=ids.unique()
                cols=scores[:,present]
                positives=ids[:,None]==present[None]
                reverse=(cols.logsumexp(0)-cols.masked_fill(~positives,-torch.inf).logsumexp(0)).mean()
    # Same total nominal auxiliary coefficient across arms. Effective strengths
    # are logged separately; no claim of equal gradient norms.
    aux=ONE_WAY_WEIGHT*(.5*(row+reverse) if mode in ("region_both","class_both") else row)
    return seg+aux,{"seg":seg.detach(),"alignment":aux.detach(),"row":row.detach(),
                    "reverse":reverse.detach(),"supervised_units":count}
