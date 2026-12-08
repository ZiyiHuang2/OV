"""Source-only pre-interaction multi-observation class prototype alignment."""
import torch
from torch.nn import functional as F


def prototypes(visual, mass, allowed, min_fraction=.5):
    # Coverage relative to all native pixels, not just non-ignored labels.
    weight=mass.float()*(mass>=min_fraction)*allowed[None,None,:]
    support=weight.sum(1)
    valid=support>=min_fraction
    z=torch.einsum("bnk,bnd->bkd",weight,visual.float())/support[:,:,None].clamp_min(1e-6)
    return F.normalize(z,dim=-1,eps=1e-6),valid


def class_balanced(values, ids, k):
    if not len(ids):
        return values.sum()*0
    count=torch.bincount(ids,minlength=k).clamp_min(1)
    return (values/count[ids]).sum()/ids.unique().numel()


def alignment_loss(global_visual, local_visual, global_mass, local_mass, text, scale,
                   *, allowed=None,min_fraction=.5):
    """V->T class CE and T->V multi-positive (all observed same-class prototypes).

    Each image and semantic class receives equal weight; unknown/ignored patches
    are not negative samples. Each positive competes with other labeled classes,
    never with another positive, preventing a single easy view from hiding others.
    """
    k=len(text)
    if allowed is None:
        allowed=torch.ones(k,dtype=torch.bool,device=text.device)
    if not bool(allowed.any()):
        raise ValueError("Alignment excludes all source classes")
    g,gv=prototypes(global_visual,global_mass,allowed,min_fraction)
    l,lv=prototypes(local_visual,local_mass,allowed,min_fraction)
    anchor=F.normalize(text.detach().float(),dim=-1,eps=1e-6)
    rows=[]; reverse=[]; n=0; paired=0
    for b in range(len(g)):
        ids=torch.cat((torch.where(gv[b])[0],torch.where(lv[b])[0]))
        if not len(ids):
            continue
        z=torch.cat((g[b,gv[b]],l[b,lv[b]]))
        scores=scale.detach().float()*(z@anchor.T)
        row=F.cross_entropy(scores.masked_fill(~allowed[None,:],-torch.inf),ids,reduction="none")
        rows.append(class_balanced(row,ids,k))
        # Equal prior mass by semantic class, not by number of prototypes.
        if ids.unique().numel()>1:
            val=scores[torch.arange(len(ids),device=ids.device),ids]
            counts=torch.bincount(ids,minlength=k).clamp_min(1)
            candidates=scores[:,ids].T-counts[ids].float().log()[None,:]
            neg=candidates.masked_fill(ids[:,None]==ids[None,:],-torch.inf).logsumexp(-1)
            reverse.append(class_balanced(torch.logaddexp(val,neg)-val,ids,k))
        else:
            reverse.append(scores.sum()*0)
        n+=len(ids)
        paired+=int((gv[b]&lv[b]).sum())
    zero=(global_visual.sum()+local_visual.sum()).float()*0
    row=torch.stack(rows).mean() if rows else zero
    rev=torch.stack(reverse).mean() if reverse else zero
    return .5*(row+rev),{"row":row.detach(),"reverse":rev.detach(),
                         "prototypes":n,"paired_classes":paired}
