"""N-series training: source-only Best/Latest; target eval never chooses weights."""
import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import time
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from nmodel import NModel, ARMS
from multiview import train_collate, infer_multiview, window_geometry
from alignment import alignment_loss
from data import ManifestData
from encoder import load_encoder, sha256_file
from inference import metrics
from run_transfer import atomic_save, report, seed_everything, device_rng, schedule
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ov_transfer_next"))
from text_bank import PROMPTS

SCHEMA="nseries-v1"


def source_identity(source):
    tr=ManifestData(source,"train");val=ManifestData(source,"val")
    if tr.ignore!=val.ignore:
        raise ValueError("Source train/val ignore mismatch")
    for k in ("file_name","sem_seg_file_name"):
        if {(tr.root/r[k]).resolve() for r in tr.rows}&{(val.root/r[k]).resolve() for r in val.rows}:
            raise ValueError("Source train and validation overlap by path")
    return {"manifest":tr.manifest_sha256,"train_vocab":tr.vocab_sha256,
            "val_vocab":val.vocab_sha256,"train_images":len(tr),"val_images":len(val),
            "classes":tr.classes,"val_classes":val.classes,"ignore":tr.ignore}


def code_hashes():
    root=Path(__file__).resolve().parent
    paths=[p for p in root.glob("*.py") if not p.name.startswith("test_")]
    for directory,names in (("ov_transfer",("core.py","configs.py","data.py","encoder.py",
                                  "inference.py","run_transfer.py","objectives.py")),
                            ("clip_dinov3",("combination_core.py","semantic_exchange.py","isaid_protocol.py")),
                            ("ov_transfer_next",("text_bank.py",))):
        paths.extend(root.parent/directory/name for name in names)
    return {str(p.relative_to(root.parent)):sha256_file(p) for p in paths}


def make_meta(a,source,train_len):
    config={k:getattr(a,k) for k in ("arm","size","rank","epochs","batch_size","microbatch_size",
          "lr","weight_decay","warmup","precision","augment","seed","fraction",
          "window","stride","lambda_align","purity","exclude_align","val_mode","train_limit","val_limit")}
    return {"schema":SCHEMA,"source_name":a.source_name,"source":source,"weights":a.hashes,
            "prompts":list(PROMPTS),"code":code_hashes(),"steps":a.epochs*math.ceil(train_len/a.batch_size),
            **config}


def new_model(a,device,arm,rank,size):
    encoder=load_encoder(a.dinov3_repo,a.backbone,a.head,a.bpe,a.hashes,tune_qv=False)
    torch.manual_seed(a.seed)
    return NModel(encoder,arm,size,rank).to(device)


def allowed_classes(classes, exclusions, device):
    names={x.strip().casefold() for x in exclusions}
    return torch.tensor([x.strip().casefold() not in names for x in classes],device=device)


@torch.no_grad()
def validate(model,data,text,device,a,mode,rotations):
    model.eval()
    k=len(data.classes)
    cm=torch.zeros((k,k),dtype=torch.long,device=device)
    ids_hash=hashlib.sha256();data_hash=hashlib.sha256();t0=time.perf_counter()
    for image,label,ids,digests in DataLoader(data,batch_size=1,num_workers=a.workers):
        image,label=image.to(device),label.to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=a.precision=="bf16"):
            logits=infer_multiview(model,image,text,mode=mode,fraction=a.fraction,
                          max_window=a.window,max_stride=a.stride,rotations=rotations)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Nonfinite logits: {ids}")
        p=logits.argmax(1)
        valid=label!=data.ignore
        cm+=torch.bincount(label[valid]*k+p[valid],minlength=k*k).reshape(k,k)
        ids_hash.update((ids[0]+"\n").encode())
        if digests[0]:
            data_hash.update(bytes.fromhex(digests[0]))
    return {**metrics(cm.cpu(),data.classes),"images":len(data),
            "manifest_sha256":data.manifest_sha256,"vocab_sha256":data.vocab_sha256,
            "ordered_ids_sha256":ids_hash.hexdigest(),
            "target_data_sha256":data_hash.hexdigest() if data.hash_rows else None,
            "mode":mode,"fraction":a.fraction,"window":a.window,"stride":a.stride,
            "rotations":list(rotations),"seconds":time.perf_counter()-t0}


def active_alignment(batch,allowed,purity):
    # Identical validity criterion as alignment.prototypes: a qualifying patch
    # has at least purity native-pixel coverage, hence enough total support.
    g=((batch["global_mass"]>=purity)&allowed[None,None,:]).any((1,2))
    l=((batch["local_mass"]>=purity)&allowed[None,None,:]).any((1,2))
    return int((g|l).sum())


def ce_sum(logits,target,ignore):
    # sum reduction is zero for fully ignored crops (no NaN mean).
    return F.cross_entropy(logits.float(),target,ignore_index=ignore,reduction="sum")


def optimize_batch(model,batch,text,ignore,allowed,a,opt,device):
    keys=("global_image","local_image","global_label","local_label","box",
          "global_mass","local_mass")
    batch={key:batch[key].to(device,non_blocking=True) if batch[key] is not None else None for key in keys}
    totals=[int((batch[k]!=ignore).sum()) for k in ("global_label","local_label")]
    nviews=sum(x>0 for x in totals)
    if not nviews:
        raise ValueError("Fully ignored effective batch")
    nactive=active_alignment(batch,allowed,a.purity) if model.use_alignment else 0
    sums={"seg":0.,"alignment":0.,"prototypes":0,"paired_classes":0}
    opt.zero_grad(set_to_none=True)
    for start in range(0,len(batch["box"]),a.microbatch_size):
        m={k:v[start:start+a.microbatch_size] if v is not None else None for k,v in batch.items()}
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=a.precision=="bf16"):
            out=model(m["global_image"],m["local_image"],text,m["box"])
        # Normalize against the effective batch, not each microbatch.
        seg=(ce_sum(out["global_logits"],m["global_label"],ignore)/max(1,totals[0])
             +ce_sum(out["fused_logits"],m["local_label"],ignore)/max(1,totals[1]))/nviews
        aux=seg.new_zeros(())
        if model.use_alignment:
            aux,info=alignment_loss(out["global_visual"],out["local_visual"],m["global_mass"],
                  m["local_mass"],text,model.encoder.scale,allowed=allowed,min_fraction=a.purity)
            aux=aux*(active_alignment(m,allowed,a.purity)/max(1,nactive))
            for key in ("prototypes","paired_classes"):
                sums[key]+=info[key]
        loss=seg+a.lambda_align*aux
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite N-series loss")
        loss.backward()
        sums["seg"]+=float(seg.detach());sums["alignment"]+=float(aux.detach())
    params=[p for p in model.parameters() if p.requires_grad]
    missing=[n for n,p in model.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError(f"Disconnected trainable parameters: {missing}")
    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    opt.step()
    return sums


def train(a,device,source):
    data=ManifestData(a.source_manifest,"train",a.train_limit)
    val=ManifestData(a.source_manifest,"val",a.val_limit)
    meta=make_meta(a,source,len(data))
    budget=meta["steps"]
    model=new_model(a,device,a.arm,a.rank,a.size)
    text=model.encoder.text_features(data.classes,PROMPTS).detach()
    val_text=model.encoder.text_features(val.classes,PROMPTS).detach()
    allowed=allowed_classes(data.classes,a.exclude_align,device)
    if model.use_alignment and not bool(allowed.any()):
        raise ValueError("No alignment classes remain")
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                          lr=a.lr,weight_decay=a.weight_decay)
    step=epoch=cursor=seen=0
    history=[];best=None;best_epoch=None
    accumulated={"seg":0.,"alignment":0.,"prototypes":0,"paired_classes":0}
    frozen=[(p,p._version) for p in model.encoder.parameters()]
    latest=a.output/"latest.pt"
    best_path=a.output/"best.pt"
    pending=a.output/"best.pending.pt"
    def matches_best(path):
        if best is None or not path.exists():
            return False
        ck=torch.load(path,map_location="cpu",weights_only=True)
        return (ck.get("kind")=="eval" and ck.get("meta")==meta and
                ck.get("epoch")==best_epoch and ck.get("source_val_miou")==best)
    if a.resume:
        state=torch.load(latest,map_location="cpu",weights_only=True)
        if state["kind"]!="resume" or state["meta"]!=meta:
            raise ValueError("Resume requires identical recipe, source, code and weights")
        model.restore(state["model"]);opt.load_state_dict(state["optimizer"])
        step,epoch,cursor,seen,history,best,best_epoch,accumulated=(
              state[k] for k in ("step","epoch","cursor","seen","history","best","best_epoch","accumulated"))
        torch.set_rng_state(state["rng_cpu"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(state["rng_cuda"],device)
        # Complete or discard an interrupted two-file best/latest transaction.
        if pending.exists():
            if matches_best(pending):
                pending.replace(best_path)
            else:
                pending.unlink()
        if best is not None and not matches_best(best_path):
            raise ValueError("Retained best checkpoint does not match resume state")
        if best is None and best_path.exists():
            raise ValueError("Unexpected best checkpoint without source validation")
    stop=min(budget,a.max_steps or budget)
    if step>=stop:
        raise ValueError("Already reached stop")
    def save_latest():
        atomic_save(latest,{"kind":"resume","meta":meta,"model":model.export(),"optimizer":opt.state_dict(),
                 "step":step,"epoch":epoch,"cursor":cursor,"seen":seen,"history":history,
                 "best":best,"best_epoch":best_epoch,"accumulated":accumulated,
                 "rng_cpu":torch.get_rng_state(),"rng_cuda":device_rng(device)})
    # A loadable step-zero checkpoint is present even if the first val/save
    # transaction is interrupted.
    if not a.resume:
        save_latest()
    t0=time.perf_counter()
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while step<stop:
        model.train()
        order=torch.randperm(len(data),generator=torch.Generator().manual_seed(a.seed+epoch)).tolist()
        loader=DataLoader(data,batch_size=a.batch_size,sampler=order[cursor:],
            num_workers=a.workers,pin_memory=device.type=="cuda",
            generator=torch.Generator().manual_seed(a.seed+epoch),
            collate_fn=partial(train_collate,size=a.size,classes=len(data.classes),ignore=data.ignore,
                           seed=a.seed,epoch=epoch,fraction=a.fraction,max_window=a.window,
                           max_stride=a.stride,augment=a.augment,alignment=model.use_alignment))
        for batch in loader:
            for group in opt.param_groups:
                group["lr"]=a.lr*schedule(step,budget,a.warmup)
            vals=optimize_batch(model,batch,text,data.ignore,allowed,a,opt,device)
            for key in accumulated:
                accumulated[key]+=vals[key]
            m=len(batch["ids"]);cursor+=m;seen+=m;step+=1
            if step<=3 or step%100==0:
                print(f"{a.arm} step={step}/{budget} epoch={epoch+1} seg={vals['seg']:.5f} align={vals['alignment']:.5f} proto={vals['prototypes']} paired={vals['paired_classes']}",flush=True)
            end_epoch=cursor==len(order)
            if end_epoch:
                epoch+=1;cursor=0
                # Best uses only a fixed source-val protocol, never the target set.
                source_val=validate(model,val,val_text,device,a,a.val_mode,(0,))
                m=source_val["miou_percent"]
                if m is None or not math.isfinite(m):
                    raise RuntimeError("Source validation produced no finite mIoU")
                history.append({"epoch":epoch,"step":step,**source_val})
                improved=best is None or m>best
                if improved:
                    best,best_epoch=m,epoch
                    atomic_save(pending,{"kind":"eval","meta":meta,"model":model.export(),
                                     "step":step,"epoch":epoch,"source_val_miou":best})
                # Commit latest first; a resume can promote the staged best if
                # the process dies before the atomic rename.
                save_latest()
                if improved:
                    pending.replace(best_path)
                report(a.output/"source_val_history.json",{"history":history,"best_epoch":best_epoch,"best":best})
                print(f"{a.arm} source epoch={epoch} mIoU={m:.4f} best={best:.4f}",flush=True)
                break
            if step%a.save_every==0 or step==stop:
                save_latest()
            if step==stop:
                break
    if any(p._version!=v or p.grad is not None for p,v in frozen):
        raise RuntimeError("Frozen encoder was changed")
    report(a.output/"source_val_history.json",{"history":history,"best_epoch":best_epoch,"best":best})
    report(a.output/"train_report.json",{**meta,"step":step,"epoch":epoch,"seen_images":seen,
           "complete":step==budget,"best_epoch":best_epoch,"best_source_miou":best,
           "mean_seg":accumulated["seg"]/step,"mean_alignment":accumulated["alignment"]/step,
           "prototypes":accumulated["prototypes"],"paired_classes":accumulated["paired_classes"],
           "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
           "seconds_this_invocation":time.perf_counter()-t0,
           "peak_cuda_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None})


def evaluate(a,device,source):
    state=torch.load(a.checkpoint,map_location="cpu",weights_only=True);meta=state["meta"]
    if state["kind"]!="eval" or meta["schema"]!=SCHEMA or meta["source"]!=source or (
        meta["source_name"]!=a.source_name or meta["weights"]!=a.hashes or meta["code"]!=code_hashes()
        or meta["prompts"]!=list(PROMPTS)):
        raise ValueError("Invalid checkpoint provenance")
    if (meta["train_limit"] is not None or meta["val_limit"] is not None) and a.limit is None:
        raise ValueError("Smoke checkpoint cannot produce unrestricted evaluation")
    # Geometry is part of trained recipe, never silently changed per target.
    for key in ("fraction","window","stride"):
        setattr(a,key,meta[key])
    data=ManifestData(a.manifest,"val",a.limit,hash_rows=True)
    tr=ManifestData(a.source_manifest,"train")
    for key in ("file_name","sem_seg_file_name"):
        if {(tr.root/r[key]).resolve() for r in tr.rows}&{(data.root/r[key]).resolve() for r in data.rows}:
            raise ValueError("Source/target overlap by path")
    model=new_model(a,device,meta["arm"],meta["rank"],meta["size"])
    model.restore(state["model"])
    text=model.encoder.text_features(data.classes,PROMPTS)
    result=validate(model,data,text,device,a,a.mode,a.rotations)
    report(a.output/"report.json",{**result,"schema":SCHEMA,"dataset":a.dataset_name,
           "checkpoint_training":meta,"checkpoint_sha256":sha256_file(a.checkpoint),
           "checkpoint_step":state["step"],"checkpoint_epoch":state["epoch"],
           "eval_classes":data.classes,"ignore_id":data.ignore,"precision":a.precision,"limit":a.limit})
    print(f"{a.dataset_name}: {result['miou_percent']} mIoU",flush=True)


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("train","eval"))
    for n in ("source-manifest","dinov3-repo","backbone","head","bpe","output"):
        p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--source-name",required=True)
    for n in ("backbone","head","bpe"):
        p.add_argument("--"+n+"-sha256",required=True)
    p.add_argument("--arm",choices=tuple(ARMS))
    for key,value in (("size",384),("rank",64),("epochs",5),("batch-size",8),
                      ("microbatch-size",4),("warmup",300),("seed",42),("workers",4),
                      ("window",512),("stride",256),("save-every",500)):
        p.add_argument("--"+key,type=int,default=value)
    for key,value in (("lr",2e-4),("weight-decay",.01),("fraction",.5),("lambda-align",.1),("purity",.5)):
        p.add_argument("--"+key,type=float,default=value)
    for key in ("max-steps","train-limit","val-limit","limit"):
        p.add_argument("--"+key,type=int)
    p.add_argument("--exclude-align",nargs="*",default=["background","unknown","unlabeled","unlabelled"])
    p.add_argument("--precision",choices=("fp32","bf16"),default="bf16")
    p.add_argument("--augment",choices=("d4","none"),default="d4")
    p.add_argument("--val-mode",choices=("whole_plus_slide","whole","slide"),default="whole_plus_slide")
    p.add_argument("--mode",choices=("whole_plus_slide","whole","slide"),default="whole_plus_slide")
    p.add_argument("--rotations",nargs="+",type=int,default=[0])
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--manifest",type=Path);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--dataset-name")
    a=p.parse_args(argv)
    if min(a.size,a.rank,a.epochs,a.batch_size,a.microbatch_size,a.save_every)<=0 or a.size%16 or a.microbatch_size>a.batch_size:
        p.error("Invalid training dimensions or budget")
    if not (0<a.fraction<=1 and 0<a.purity<=1 and 0<a.stride<=a.window and a.lr>0
            and a.weight_decay>=0 and a.lambda_align>0 and a.warmup>=0 and a.workers>=0):
        p.error("Invalid training or geometry policy")
    if any(v is not None and v<=0 for v in (a.max_steps,a.train_limit,a.val_limit,a.limit)):
        p.error("Limits must be positive")
    if a.command=="train" and (not a.arm or a.manifest or a.checkpoint or a.dataset_name or a.limit is not None):
        p.error("Training uses source data only")
    if a.command=="eval" and (a.arm or a.resume or not(a.manifest and a.checkpoint and a.dataset_name)
                              or any(v is not None for v in (a.train_limit,a.val_limit,a.max_steps))):
        p.error("Evaluation takes an explicit best checkpoint and target manifest")
    if not a.rotations or len(set(a.rotations))!=len(a.rotations) or any(x not in (0,90,180,270) for x in a.rotations):
        p.error("Invalid rotations")
    a.hashes={n:getattr(a,n+"_sha256").lower() for n in ("backbone","head","bpe")}
    if any(len(v)!=64 or any(c not in "0123456789abcdef" for c in v) for v in a.hashes.values()):
        p.error("SHA256 weights identity required")
    return a


def main():
    a=parse()
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if a.precision=="bf16":
        if device.type!="cuda":
            raise RuntimeError("Formal BF16 uses a real supported CUDA device")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 unsupported on selected GPU")
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(a.output)
    if a.resume and not (a.output/"latest.pt").exists():
        raise FileNotFoundError("No latest.pt to resume")
    a.output.mkdir(exist_ok=True,parents=True)
    seed_everything(a.seed)
    source=source_identity(a.source_manifest)
    if a.command=="train":
        train(a,device,source)
    else:
        evaluate(a,device,source)


if __name__=="__main__":
    main()
