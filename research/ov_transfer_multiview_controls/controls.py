"""Read-only A04 control and real-weight large-image preflight.

No changes to N00–N03 training, architecture, or checkpoint format.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ov_transfer_multiview"))
from nmodel import NModel
from multiview import infer_multiview, window_geometry
from run_nseries import SCHEMA, code_hashes, source_identity, new_model, PROMPTS
from inference import infer, starts, metrics
from data import ManifestData
from encoder import sha256_file
from run_transfer import report, seed_everything
from text_bank import build_text_bank

CONTROL_SCHEMA="nseries-readonly-control-v1"


def legacy_source(source,source_name):
    return {"name":source_name,"manifest_sha256":source["manifest"],
            "vocab_sha256":source["train_vocab"],"classes":source["classes"],
            "train_images":source["train_images"],"ignore_id":source["ignore"]}


def check_a04_metadata(state,source,args):
    """Fail closed on unknown, tuned, smoke, or incompatible checkpoint formats."""
    m=state["meta"]
    required={"schema":"mseries-v2-2","arm":"A04-P10","tune":"frozen",
              "upsampler":"guided","decode_resolution":"grid4","anyup_identity":None,
              "descriptions_sha256":None,"prompts":list(PROMPTS),"weights":args.hashes,
              "source":legacy_source(source,args.source_name),"size":args.size,"rank":args.rank}
    if state["kind"]!="eval" or any(k not in m or m[k]!=v for k,v in required.items()):
        raise ValueError("Incompatible A04 checkpoint metadata; inspect original run before adapting")
    if m.get("limit") is not None:
        raise ValueError("Smoke A04 checkpoint is not a formal control")
    if not isinstance(state["step"],int) or not 0<state["step"]<=m["steps"]:
        raise ValueError("Invalid source-selected evaluation step")
    # Validate execution-relevant code; historical training runner may differ.
    for section,dirname,files in (
        ("legacy","ov_transfer",("core.py","configs.py","encoder.py","inference.py")),
        ("legacy","clip_dinov3",("combination_core.py","semantic_exchange.py")),
        ("next","ov_transfer_next",("next_core.py","next_model.py","text_bank.py"))):
        for file in files:
            expected=m["code"][section].get(file)
            if not expected or sha256_file(ROOT/dirname/file)!=expected:
                raise ValueError(f"A04 execution dependency mismatch: {dirname}/{file}")
    return m


def import_legacy_head(model,state):
    """Exact A04-P10 wrapper prefix; no partial or non-strict load."""
    saved=state["model"]
    if set(saved)!={"head","encoder_delta"} or saved["encoder_delta"]!={}:
        raise ValueError("Expected a frozen historical export")
    weights=saved["head"]
    if not weights or any(not k.startswith("legacy.") for k in weights):
        raise ValueError("Expected NextHead.legacy A04 state dictionary")
    model.restore({"head":{k[len("legacy."):]:v for k,v in weights.items()},"cross":None})
    return model


def check_target(source, target):
    for key in ("file_name","sem_seg_file_name"):
        if {(source.root/r[key]).resolve() for r in source.rows}&{(target.root/r[key]).resolve() for r in target.rows}:
            raise ValueError("Source train/target overlap by path")


def counts(h,w,rule,mode,fraction,window,stride,rotations=(0,)):
    if mode=="whole":
        return len(rotations),0
    side,step=(window,stride) if rule=="fixed" else window_geometry(h,w,fraction,window,stride)
    tiles=len(starts(h,side,step))*len(starts(w,side,step))*len(rotations)
    # Relative N always encodes global once even for slide-only; fixed A04
    # does not need global context in slide mode.
    global_views=len(rotations) if rule=="relative" or mode=="whole_plus_slide" else 0
    return global_views,tiles


def predict(model,im,text,rule,mode,args):
    if rule=="fixed":
        return infer(lambda image,words:model.decode(model.encode(image,words),words,image.shape[-2:]),
                     im,text,mode,args.window,args.stride,args.rotations)
    return infer_multiview(model,im,text,mode=mode,fraction=args.fraction,max_window=args.window,
                           max_stride=args.stride,rotations=args.rotations)


def cuda_start(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def cuda_finish(device,t0):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return {"seconds":time.perf_counter()-t0,
            "peak_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None,
            "peak_reserved_mib":torch.cuda.max_memory_reserved(device)/2**20 if device.type=="cuda" else None}


@torch.no_grad()
def a04_control(args,device,source):
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    meta=check_a04_metadata(state,source,args)
    model=import_legacy_head(new_model(args,device,"N00",args.rank,args.size),state).eval()
    data=ManifestData(args.manifest[0],"val",args.limit,hash_rows=True)
    check_target(ManifestData(args.source_manifest,"train"),data)
    # Check the original M runner's text path against N's text path.
    text=model.encoder.text_features(data.classes,PROMPTS)
    historical=build_text_bank(model.encoder,data.classes,PROMPTS)[0]
    torch.testing.assert_close(text,historical,rtol=1e-5,atol=1e-6)
    text_difference=float((text-historical).abs().max())
    # Exactly the same loaded head and text anchor used for both observations.
    text=historical
    k=len(data.classes)
    cm=torch.zeros((k,k),dtype=torch.long,device=device)
    samples=hashlib.sha256();content=hashlib.sha256()
    sum_global=sum_tiles=0
    t0=cuda_start(device)
    for image,label,ids,digests in DataLoader(data,batch_size=1,num_workers=args.workers):
        image,label=image.to(device),label.to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=args.precision=="bf16"):
            logits=predict(model,image,text,args.window_rule,args.mode,args)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Nonfinite A04 scores: {ids}")
        p=logits.argmax(1);valid=label!=data.ignore
        cm+=torch.bincount(label[valid]*k+p[valid],minlength=k*k).reshape(k,k)
        g,l=counts(*image.shape[-2:],args.window_rule,args.mode,args.fraction,args.window,args.stride,args.rotations)
        sum_global+=g;sum_tiles+=l
        samples.update((ids[0]+"\n").encode());content.update(bytes.fromhex(digests[0]))
        del logits,p
    result={**metrics(cm.cpu(),data.classes),**cuda_finish(device,t0),
            "schema":CONTROL_SCHEMA,"control_code_sha256":sha256_file(Path(__file__)),"dataset":args.dataset_name,"arm":"A04-P10",
            "checkpoint_sha256":sha256_file(args.checkpoint),"checkpoint_step":state["step"],
            "checkpoint_training":meta,"source":source,"manifest_sha256":data.manifest_sha256,
            "vocab_sha256":data.vocab_sha256,"ordered_ids_sha256":samples.hexdigest(),
            "target_data_sha256":content.hexdigest(),"eval_classes":data.classes,
            "ignore_id":data.ignore,"images":len(data),"limit":args.limit,
            "precision":args.precision,"mode":args.mode,"window_rule":args.window_rule,
            "window":args.window,"stride":args.stride,"fraction":args.fraction,
            "rotations":args.rotations,"global_views":sum_global,"local_windows":sum_tiles,
            "text_anchor_max_abs_difference":text_difference}
    report(args.output/"report.json",result)
    print(f"{args.dataset_name} A04 {args.window_rule}: {result['miou_percent']} mIoU",flush=True)


def choose_stress_samples(datasets,args):
    """Image header-only selection, no segmentation scores or target labels used."""
    by_bytes=None;by_tiles=None
    for data in datasets:
        for index,row in enumerate(data.rows):
            with Image.open(data.root/row["file_name"]) as image:
                w,h=image.size
            g,l=counts(h,w,"relative",args.mode,args.fraction,args.window,args.stride,args.rotations)
            item=(data,index,h,w,g,l)
            if by_bytes is None or h*w*len(data.classes)>by_bytes[2]*by_bytes[3]*len(by_bytes[0].classes):
                by_bytes=item
            if by_tiles is None or g+l>by_tiles[4]+by_tiles[5]:
                by_tiles=item
    if by_bytes is None:
        raise ValueError("No stress images")
    return [by_bytes] if by_bytes[:2]==by_tiles[:2] else [by_bytes,by_tiles]


@torch.no_grad()
def n_preflight(args,device,source):
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    m=state["meta"]
    if (state["kind"] not in ("resume","eval") or m["schema"]!=SCHEMA or
        m["source"]!=source or m["source_name"]!=args.source_name or m["weights"]!=args.hashes or
        m["code"]!=code_hashes() or m["prompts"]!=list(PROMPTS)):
        raise ValueError("N checkpoint identity mismatch")
    if m["arm"]!="N03" or not 0<state["step"]<=m["steps"]:
        raise ValueError("Use N03 after at least one real optimizer update")
    if m["size"]!=args.size or m["rank"]!=args.rank:
        raise ValueError("N03 geometry/rank mismatch")
    for key in ("window","stride","fraction"):
        if getattr(args,key)!=m[key]:
            raise ValueError(f"Preflight must use checkpoint geometry: {key}")
    if args.mode!="whole_plus_slide":
        raise ValueError("Stress test must exercise full combined inference")
    model=new_model(args,device,m["arm"],m["rank"],m["size"]).eval()
    model.restore(state["model"])
    source_train=ManifestData(args.source_manifest,"train")
    datasets=[ManifestData(path,"val") for path in args.manifest]
    for data in datasets:
        check_target(source_train,data)
    saved=[]
    for data,index,h,w,g,l in choose_stress_samples(datasets,args):
        # Read RGB only: target masks not used to make preflight decisions.
        with Image.open(data.root/data.rows[index]["file_name"]) as src:
            import numpy as np
            image=torch.from_numpy(np.array(src.convert("RGB"))).permute(2,0,1)[None].to(device)
        text=model.encoder.text_features(data.classes,PROMPTS)
        t0=cuda_start(device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=args.precision=="bf16"):
            logits=predict(model,image,text,"relative",args.mode,args)
        if logits.shape!=(1,len(data.classes),h,w) or not torch.isfinite(logits).all():
            raise RuntimeError("Large image output contract failed")
        saved.append({"manifest_sha256":data.manifest_sha256,
                      "sample_id":data.rows[index]["sample_id"],"height":h,"width":w,
                      "classes":len(data.classes),"global_views":g,"local_windows":l,
                      "logits_mib":logits.numel()*logits.element_size()/2**20,
                      **cuda_finish(device,t0)})
        print(saved[-1],flush=True)
        del logits,image,text
    report(args.output/"preflight.json",{"schema":CONTROL_SCHEMA,"control_code_sha256":sha256_file(Path(__file__)),"kind":"large-image-preflight",
            "arm":m["arm"],"checkpoint_sha256":sha256_file(args.checkpoint),"step":state["step"],
            "device":str(device),"precision":args.precision,"mode":args.mode,
            "rotations":args.rotations,"samples":saved,
            "note":"Shape/finite/memory/time checks only; not target metric selection"})


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("a04-eval","n-preflight"))
    for key in ("source-manifest","dinov3-repo","backbone","head","bpe","output","checkpoint"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--manifest",type=Path,action="append",required=True)
    p.add_argument("--source-name",required=True);p.add_argument("--dataset-name")
    for key in ("backbone","head","bpe"):
        p.add_argument("--"+key+"-sha256",required=True)
    for key,val in (("size",384),("rank",64),("workers",4),("seed",42),("window",512),("stride",256)):
        p.add_argument("--"+key,type=int,default=val)
    p.add_argument("--fraction",type=float,default=.5)
    p.add_argument("--window-rule",choices=("fixed","relative"),default="relative")
    p.add_argument("--mode",choices=("whole","slide","whole_plus_slide"),default="whole_plus_slide")
    p.add_argument("--rotations",type=int,nargs="+",default=[0])
    p.add_argument("--precision",choices=("fp32","bf16"),default="bf16")
    p.add_argument("--device",default="cuda");p.add_argument("--limit",type=int)
    a=p.parse_args(argv)
    if min(a.size,a.rank,a.window,a.stride)<=0 or a.size%16 or a.stride>a.window or a.workers<0 or not 0<a.fraction<=1:
        p.error("Invalid geometry")
    if not a.rotations or len(set(a.rotations))!=len(a.rotations) or any(x not in (0,90,180,270) for x in a.rotations):
        p.error("Invalid rotations")
    if a.command=="a04-eval" and (len(a.manifest)!=1 or not a.dataset_name or (a.limit is not None and a.limit<=0)):
        p.error("A04 control needs one full target manifest and a dataset name")
    if a.command=="n-preflight" and (a.limit is not None or a.dataset_name or a.window_rule!="relative"):
        p.error("Preflight scans complete manifest headers; no target metric selection")
    a.hashes={k:getattr(a,k+"_sha256").lower() for k in ("backbone","head","bpe")}
    if any(len(v)!=64 or any(c not in "0123456789abcdef" for c in v) for v in a.hashes.values()):
        p.error("Invalid SHA256")
    return a


def main():
    a=parse()
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if a.precision=="bf16":
        if device.type!="cuda":
            raise RuntimeError("BF16 formal mode requires CUDA")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Device does not support BF16")
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True,exist_ok=True)
    seed_everything(a.seed)
    source=source_identity(a.source_manifest)
    if a.command=="a04-eval":
        a04_control(a,device,source)
    else:
        n_preflight(a,device,source)


if __name__=="__main__":
    main()
