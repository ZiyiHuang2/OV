"""Tensor-only production-width check. Does not benchmark real image performance."""
import json
import time
import torch
from core import TransferHead
from configs import VARIANTS
from objectives import objective

def main():
    torch.set_num_threads(2)
    g=torch.Generator().manual_seed(123)
    raw=torch.randn((1,576,1024),generator=g)
    layers=tuple(torch.randn(raw.shape,generator=g) for _ in range(3))+(raw,)
    text=torch.randn(15,1024,generator=g)
    labels=torch.randint(15,(1,256,256),generator=g)
    labels[:,:10]=255
    for name,variant in VARIANTS.items():
        torch.manual_seed(42)
        net=TransferHead(variant,1024,rank=64)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        start=time.perf_counter()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            r=net(raw,layers,text,(24,24),(256,256),torch.tensor(12.))
            loss,_=objective(r,labels,text,(24,24),torch.tensor(12.),255,variant.supervision)
            if not torch.isfinite(loss):
                raise RuntimeError(name)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            net.eval()
            q=net(raw,layers,torch.randn(23,1024),(24,24),(256,256),torch.tensor(12.))
            if q["logits"].shape!=(1,23,256,256) or not torch.isfinite(q["logits"]).all():
                raise RuntimeError(name)
        print(json.dumps({"arm":name,"head_parameters":sum(p.numel() for p in net.parameters()),
                          "loss":float(loss),"seconds":time.perf_counter()-start}),flush=True)

if __name__=="__main__":main()
