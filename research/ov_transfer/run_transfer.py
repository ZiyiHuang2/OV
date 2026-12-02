"""Full15-only source training and direct transfer. No target optimization."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from configs import VARIANTS, Variant, resolve
from core import TransferHead, cosine, map_grid
from data import ManifestData, source_identity, check_external_source
from encoder import load_encoder, PROMPTS, UPSTREAM_SHA, LAYERS, sha256_file
from inference import infer, metrics
from objectives import objective

SCHEMA=1

class TransferModel(nn.Module):
    def __init__(self,encoder,variant,rank,size):
        super().__init__()
        self.encoder=encoder
        self.variant=variant
        self.size=size
        self.head=TransferHead(variant,encoder.dim,rank=rank) if variant else None

    def forward(self,images,text):
        raw,layers,grid=self.encoder(images,self.size)
        if self.head is None:
            score=self.encoder.scale*cosine(raw,text)
            logits=F.interpolate(map_grid(score,grid),images.shape[-2:],mode="bilinear",align_corners=False)
            return {"logits":logits,"native_logits":map_grid(score,grid)}
        return self.head(raw,layers,text,grid,images.shape[-2:],self.encoder.scale)

    def export(self):
        return {"head":self.head.state_dict(),
                "qv":{n:p.detach() for n,p in self.encoder.named_parameters() if p.requires_grad}}

    def restore(self,state):
        self.head.load_state_dict(state["head"],strict=True)
        expected={n:p for n,p in self.encoder.named_parameters() if p.requires_grad}
        if set(state["qv"])!=set(expected):
            raise ValueError("QV checkpoint keys mismatch")
        with torch.no_grad():
            for n,p in expected.items():
                if state["qv"][n].shape!=p.shape:
                    raise ValueError(f"Unexpected QV shape: {n}")
                p.copy_(state["qv"][n])


def atomic_save(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)

def report(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def device_rng(device):
    return torch.cuda.get_rng_state(device) if device.type=="cuda" else None

def code_identity():
    root=Path(__file__).resolve().parent
    # Include the reused cost decoder, pooling and data-audit contracts.
    paths=list(root.glob("*.py"))+[root.parent/"clip_dinov3"/n for n in
                                   ("combination_core.py","semantic_exchange.py","isaid_protocol.py","prepare_isaid.py")]
    return {p.name:sha256_file(p) for p in sorted(paths) if not p.name.startswith("test_")}

def metadata(args,source,variant):
    return {"schema":SCHEMA,"variant":asdict(variant),"source":source,
            "weights":args.hashes,"dinov3_upstream":UPSTREAM_SHA,"feature_layers":LAYERS,
            "dense_readout":"raw_backbone_patches+text_second_half",
            "prompts":list(args.prompts),"size":args.size,"rank":args.rank,"seed":args.seed,
            "batch_size":args.batch_size,"epochs":args.epochs,"lr":args.lr,"qv_lr":args.qv_lr,
            "weight_decay":args.weight_decay,"warmup":args.warmup,"min_lr_ratio":.1,
            "grad_clip":1.,"limit":args.limit,"code":code_identity(),
            "torch_version":str(torch.__version__),"device_type":torch.device(args.device).type,
            "device_name":torch.cuda.get_device_name(torch.device(args.device)) if torch.device(args.device).type=="cuda" else "CPU"}

def schedule(step,total,warmup):
    warmup=min(warmup,total//10)
    if step<warmup: return (step+1)/warmup
    p=(step-warmup)/max(1,total-warmup-1)
    return .1+.9*.5*(1+math.cos(math.pi*min(1,p)))

def train(args,model,data,meta,device):
    model.train()
    text=model.encoder.text_features(data.classes,args.prompts)
    head=list(model.head.parameters())
    qv=[p for p in model.encoder.parameters() if p.requires_grad]
    groups=[{"params":head,"lr":args.lr}]
    if qv: groups.append({"params":qv,"lr":args.qv_lr})
    opt=torch.optim.AdamW(groups,weight_decay=args.weight_decay)
    total=math.ceil(len(data)/args.batch_size)*args.epochs
    epoch=cursor=step=seen=0
    gradient_audit={}
    stats={"seg":0.,"alignment":0.,"row":0.,"reverse":0.,"supervised_units":0,"grad_norm":0.}
    frozen=[(p,p._version) for p in model.encoder.parameters() if not p.requires_grad]
    state_path=args.output/"state.pt"
    if args.resume:
        state=torch.load(state_path,map_location="cpu",weights_only=True)
        if state["meta"]!=meta or state["kind"]!="resume":
            raise ValueError("Checkpoint metadata mismatch: exact resume refused")
        model.restore(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch,cursor,step,seen=(state[k] for k in ("epoch","cursor","step","seen"))
        stats=state["stats"]
        gradient_audit=state.get("gradient_audit",{})
        torch.set_rng_state(state["rng_cpu"])
        if device.type=="cuda": torch.cuda.set_rng_state(state["rng_cuda"],device)
    if step>total or (args.max_steps is not None and step>=args.max_steps and step<total):
        raise ValueError("Checkpoint already reached requested stopping point")
    def save_state(e,c):
        atomic_save(state_path,{"kind":"resume","meta":meta,"model":model.export(),
                "optimizer":opt.state_dict(),"epoch":e,"cursor":c,"step":step,"seen":seen,
                "stats":stats,"gradient_audit":gradient_audit,"rng_cpu":torch.get_rng_state(),"rng_cuda":device_rng(device)})
    start=time.perf_counter()
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    for e in range(epoch,args.epochs) if step<total else ():
        order=torch.randperm(len(data),generator=torch.Generator().manual_seed(args.seed+e)).tolist()
        c=cursor if e==epoch else 0
        loader=DataLoader(data,batch_size=args.batch_size,sampler=order[c:],num_workers=args.workers,
                          pin_memory=device.type=="cuda",generator=torch.Generator().manual_seed(args.seed+e))
        for images,labels,ids,_ in loader:
            images=images.to(device,non_blocking=True); labels=labels.to(device,non_blocking=True)
            if not (labels!=data.ignore).any():
                raise RuntimeError(f"Fully ignored batch would change the update budget: {ids}")
            factor=schedule(step,total,args.warmup)
            for group,lr in zip(opt.param_groups,(args.lr,args.qv_lr)): group["lr"]=factor*lr
            opt.zero_grad(set_to_none=True)
            result=model(images,text)
            grid=(args.size//model.encoder.patch,)*2
            loss,parts=objective(result,labels,text,grid,model.encoder.scale,data.ignore,model.variant.supervision)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {ids}")
            loss.backward()
            grad=float(nn.utils.clip_grad_norm_(head+qv,1.,error_if_nonfinite=True))
            opt.step()
            # Gradient clipping checks finite grads. First three actual updates
            # record active parameter groups, including Q/V if enabled.
            if step<3:
                active={}
                for n,p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    group="encoder.qv" if n.startswith("encoder.") else ".".join(n.split(".")[:2])
                    row=active.setdefault(group,{"tensors":0,"nonzero":0,"missing":0,"max_norm":0.})
                    row["tensors"]+=1
                    if p.grad is None:
                        row["missing"]+=1
                    else:
                        value=float(p.grad.norm())
                        row["nonzero"]+=int(value>0)
                        row["max_norm"]=max(row["max_norm"],value)
                gradient_audit[str(step+1)]=active
                print("gradient_audit="+json.dumps(active,allow_nan=False),flush=True)
                if qv and not any(p.grad is not None and p.grad.abs().max()>0 for p in qv):
                    raise RuntimeError("QV parameters received no dense-scoring gradient")
            step+=1; seen+=len(images); c+=len(images)
            for k,v in parts.items(): stats[k]+=float(v)
            stats["grad_norm"]+=grad
            if step%100==0 or step==1:
                print(f"step={step}/{total} epoch={e+1} loss={float(loss):.6f} lr={args.lr*factor:.8g}",flush=True)
            if step%args.save_every==0 or (args.max_steps and step>=args.max_steps):
                save_state(e,c)
            if args.max_steps and step>=args.max_steps: break
        if c==len(order):
            if e+1 in (5,10) and e+1<args.epochs:
                atomic_save(args.output/f"epoch_{e+1:03d}.pt",{"kind":"eval","meta":meta,
                          "model":model.export(),"step":step,"seen":seen,"completed_epochs":e+1})
            save_state(e+1,0)
        if args.max_steps and step>=args.max_steps: break
    if any(p._version!=version or p.grad is not None for p,version in frozen):
        raise RuntimeError("Frozen encoder mutated")
    complete=step==total and seen==len(data)*args.epochs
    if complete:
        atomic_save(args.output/"final.pt",{"kind":"eval","meta":meta,"model":model.export(),
                    "step":step,"seen":seen,"completed_epochs":args.epochs})
    report(args.output/"train_report.json",{**meta,"step":step,"planned_updates":total,"seen_images":seen,
           "complete":complete,"full_source":complete and args.limit is None,
           "matched_default_budget":complete and args.limit is None and args.size==384 and args.batch_size==24 and args.epochs==15 and args.seed==42,
           "gradient_audit":gradient_audit,"mean_stats":{k:v/step for k,v in stats.items()},"seconds_this_invocation":time.perf_counter()-start,
           "trainable_parameters":sum(p.numel() for p in head+qv),
           "final_sha256":sha256_file(args.output/"final.pt") if complete else None,
           "peak_cuda_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None})


@torch.no_grad()
def evaluate(args,model,data,device,checkpoint,source):
    model.eval()
    text=model.encoder.text_features(data.classes,args.prompts)
    k=len(text); confusion=torch.zeros((k,k),dtype=torch.long,device=device)
    sample_hash=hashlib.sha256(); data_hash=hashlib.sha256()
    times=[]
    def predict(im,t): return model(im,t)["logits"]
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    for images,labels,ids,digests in DataLoader(data,batch_size=1,num_workers=args.workers):
        images=images.to(device); labels=labels.to(device)
        if device.type=="cuda": torch.cuda.synchronize(device)
        start=time.perf_counter()
        logits=infer(predict,images,text,args.mode,args.window,args.stride,args.rotations)
        if device.type=="cuda": torch.cuda.synchronize(device)
        times.append(time.perf_counter()-start)
        if not torch.isfinite(logits).all(): raise RuntimeError(f"Nonfinite logits: {ids}")
        pred=logits.argmax(1); valid=labels!=data.ignore
        confusion+=torch.bincount(labels[valid]*k+pred[valid],minlength=k*k).reshape(k,k)
        sample_hash.update((ids[0]+"\n").encode())
        data_hash.update(bytes.fromhex(digests[0]))
    groups=json.loads(args.semantic_groups.read_text()) if args.semantic_groups else None
    result={"schema":SCHEMA,"dataset":args.dataset_name,"source":source,
            "checkpoint_sha256":sha256_file(args.checkpoint) if checkpoint else None,
            "checkpoint_training":checkpoint["meta"] if checkpoint else None,
            "checkpoint_step":checkpoint["step"] if checkpoint else None,
            "checkpoint_seen_images":checkpoint["seen"] if checkpoint else None,
            "checkpoint_completed_epochs":checkpoint["completed_epochs"] if checkpoint else None,
            "readout":"native" if not checkpoint else "adapted","weights":args.hashes,
            "dinov3_upstream":UPSTREAM_SHA,"code":code_identity(),"manifest_sha256":data.manifest_sha256,
            "vocab_sha256":data.vocab_sha256,"target_data_sha256":data_hash.hexdigest(),
            "ordered_ids_sha256":sample_hash.hexdigest(),"eval_classes":data.classes,
            "ignore_id":data.ignore,"images":len(data),"size":args.size,"prompts":list(args.prompts),
            "mode":args.mode,"window":args.window,"stride":args.stride,"rotations":list(args.rotations),
            "limit":args.limit,"semantic_groups":groups,"target_path_disjoint_checked":args.manifest.resolve()!=args.source_manifest.resolve(),
            "ms_per_image":1000*sum(times)/len(times),"timing":"cold-inclusive synchronized inference; excludes loading/text encoding",
            "peak_cuda_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None,
            **metrics(confusion.cpu(),data.classes,groups)}
    report(args.output/"report.json",result)
    if result["miou_percent"] is None:
        raise RuntimeError("No scorable target pixels; report saved")
    print(f"{args.dataset_name}: {result['miou_percent']:.3f} mIoU",flush=True)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("train","eval"))
    p.add_argument("--source-manifest",type=Path,required=True)
    p.add_argument("--source-audit",type=Path,required=True)
    p.add_argument("--dinov3-repo",type=Path,required=True)
    for n in ("backbone","head","bpe"):
        p.add_argument("--"+n,type=Path,required=True)
        p.add_argument("--"+n+"-sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--size",type=int,default=384)
    p.add_argument("--rank",type=int,default=64)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--prompts",nargs="+",default=list(PROMPTS))
    p.add_argument("--limit",type=int,help="Smoke only; never a formal result")
    p.add_argument("--variant",choices=tuple(VARIANTS)+("M01","M02"))
    p.add_argument("--interaction-base",choices=tuple(n for n in VARIANTS if n.startswith("A")))
    p.add_argument("--combine",nargs="+",default=[])
    p.add_argument("--batch-size",type=int,default=24)
    p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--qv-lr",type=float,default=1e-5)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--warmup",type=int,default=300)
    p.add_argument("--save-every",type=int,default=500)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--max-steps",type=int,help="Interrupt training; keep original schedule")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--dataset-name")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--native",action="store_true")
    p.add_argument("--mode",choices=("whole","slide","whole_plus_slide"),default="whole")
    p.add_argument("--window",type=int,default=512)
    p.add_argument("--stride",type=int,default=256)
    p.add_argument("--rotations",type=int,nargs="+",default=[0])
    p.add_argument("--semantic-groups",type=Path)
    args=p.parse_args()
    args.hashes={n:getattr(args,n+"_sha256").lower() for n in ("backbone","head","bpe")}
    if any(len(x)!=64 or any(c not in "0123456789abcdef" for c in x) for x in args.hashes.values()):
        p.error("All three expected SHA256 values are required")
    if args.size<=0 or args.size%16 or args.rank<4 or args.workers<0 or (args.limit is not None and args.limit<=0):
        p.error("Invalid size/rank/workers/limit")
    if args.command=="train":
        if not args.variant or args.manifest or args.checkpoint or args.native:
            p.error("Train requires a variant and uses only source-manifest")
        if min(args.epochs,args.batch_size,args.save_every)<=0 or min(args.lr,args.qv_lr)<=0 or args.warmup<0 or args.weight_decay<0 or (args.max_steps is not None and args.max_steps<=0):
            p.error("Invalid training policy")
    else:
        if bool(args.checkpoint)==args.native or not args.manifest or not args.dataset_name or args.resume or args.variant or args.interaction_base or args.combine:
            p.error("Eval requires manifest, dataset name, and exactly one of checkpoint/native")
        if not 0<args.stride<=args.window or len(set(args.rotations))!=len(args.rotations) or any(x not in (0,90,180,270) for x in args.rotations):
            p.error("Invalid inference geometry")
    return args

def main():
    args=parse()
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True,exist_ok=True)
    source=source_identity(args.source_manifest,args.source_audit)
    seed_everything(args.seed)
    checkpoint=None
    if args.command=="train":
        variant=resolve(args.variant,args.interaction_base,args.combine)
    else:
        if args.manifest.resolve()!=args.source_manifest.resolve():
            check_external_source(args.source_manifest,args.manifest)
        if args.checkpoint:
            checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
            m=checkpoint["meta"]
            if checkpoint["kind"]!="eval" or m["schema"]!=SCHEMA or m["weights"]!=args.hashes or m["source"]!=source or m["code"]!=code_identity():
                raise ValueError("Checkpoint identity/schema/source/code mismatch")
            if m["limit"] is not None and args.limit is None:
                raise ValueError("Smoke weights cannot produce an unrestricted evaluation report")
            if list(m["prompts"])!=list(args.prompts):
                raise ValueError("Evaluation prompts differ from checkpoint: use a separate explicit experiment")
            args.rank=m["rank"]
            variant=Variant(**m["variant"])
        else:
            variant=None
    enc=load_encoder(args.dinov3_repo,args.backbone,args.head,args.bpe,args.hashes,
                     tune_qv=variant.tune_qv if variant else False)
    # Prevent optional encoder adapters or factory initialization from perturbing
    # the common model-head initialization across arms.
    torch.manual_seed(args.seed)
    model=TransferModel(enc,variant,args.rank,args.size).to(device)
    if args.command=="train":
        data=ManifestData(args.source_manifest,"train",args.limit)
        train(args,model,data,metadata(args,source,variant),device)
    else:
        if checkpoint: model.restore(checkpoint["model"])
        data=ManifestData(args.manifest,"val",args.limit,hash_rows=True)
        evaluate(args,model,data,device,checkpoint,source)

if __name__=="__main__":
    main()
