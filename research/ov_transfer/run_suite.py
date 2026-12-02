"""Explicit sequential queue for one GPU. No implicit arms, target tuning or budget reduction.

Use different output roots/GPU IDs for concurrent queues. Interrupted train
can resume; completed runs are not overwritten. Real preflight is mandatory
for main queue, not for low-level manual runner.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from configs import VARIANTS, resolve
from encoder import sha256_file
from run_transfer import code_identity
from data import source_identity, evaluation_identity

def read(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("preflight","main"))
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True,choices=tuple(VARIANTS)+("M01","M02"))
    args=p.parse_args()
    spec=read(args.spec)
    if len(set(args.arms))!=len(args.arms):p.error("Duplicate arms")
    hashes={k:v.lower() for k,v in spec["weights"].items()}
    common=[]
    for key in ("source_manifest","source_audit","dinov3_repo","backbone","head","bpe","device","seed","size","rank","workers"):
        if key in spec: common+=["--"+key.replace("_","-"),str(spec[key])]
    for key in ("backbone","head","bpe"):
        common+=["--"+key+"-sha256",hashes[key]]
    if "prompts" in spec:common+=["--prompts",*spec["prompts"]]
    source=source_identity(spec["source_manifest"],spec["source_audit"])
    batch=spec.get("batch_size",24)
    epochs=spec.get("epochs",15)
    smoke=args.phase=="preflight"
    mode=spec.get("mode","whole")
    targets=[{"name":"iSAID","manifest":spec["source_manifest"]}]+spec.get("targets",[])
    if len({t["name"] for t in targets})!=len(targets) or any(not t["name"].replace("-","").replace("_","").isalnum() for t in targets):
        p.error("Dataset names must be unique safe directory names")
    runner=Path(__file__).with_name("run_transfer.py").resolve()
    def run(*opts): subprocess.run([sys.executable,str(runner),*opts,*common],check=True)
    identities={}
    def eval_expected(target,limit,checkpoint):
        key=(target["name"],limit)
        if key not in identities:identities[key]=evaluation_identity(target["manifest"],limit)
        return {**identities[key],"dataset":target["name"],"source":source,"weights":hashes,
                "checkpoint_sha256":checkpoint,"code":code_identity(),
                "size":spec.get("size",384),"prompts":spec.get("prompts",["a photo of a {}."]),
                "mode":target.get("mode",mode),"window":spec.get("window",512),"stride":spec.get("stride",256),
                "rotations":[0],"semantic_groups":read(Path(target["semantic_groups"])) if target.get("semantic_groups") else None}
    def check_eval(path,target,limit,checkpoint):
        r=read(path)
        want=eval_expected(target,limit,checkpoint)
        if any(r.get(k)!=v for k,v in want.items()) or r["miou_percent"] is None:
            raise ValueError(f"Completed evaluation identity differs: {path}")
    for arm in args.arms:
        extra=[]
        if arm=="B02" and spec.get("b02_base"):extra+=["--interaction-base",spec["b02_base"]]
        composition=spec.get("combinations",{}).get(arm,[])
        if composition:extra+=["--combine",*composition]
        variant=resolve(arm,spec.get("b02_base") if arm=="B02" else None,composition)
        from dataclasses import asdict
        expected={"variant":asdict(variant),"source":source,"weights":hashes,"code":code_identity(),
                  "seed":spec.get("seed",42),"size":spec.get("size",384),"rank":spec.get("rank",64),
                  "batch_size":batch,"epochs":1 if smoke else epochs,"limit":3*batch if smoke else None,
                  "prompts":spec.get("prompts",["a photo of a {}."]),
                  "lr":spec.get("lr",.001),"qv_lr":spec.get("qv_lr",.00001),
                  "weight_decay":spec.get("weight_decay",.01),"warmup":spec.get("warmup",300),
                  "device_type":spec.get("device","cuda").split(":")[0]}
        if not smoke:
            pre=args.root/"preflight"/arm
            r=read(pre/"train"/"train_report.json")
            expected_pre={**expected,"epochs":1,"limit":3*batch}
            if not r["complete"] or any(r.get(k)!=v for k,v in expected_pre.items()) or r["step"]!=3:
                raise ValueError(f"Missing or inconsistent actual-weight preflight: {arm}")
            # At least one real gradient in every active top-level trainable group.
            activity={}
            for step in r["gradient_audit"].values():
                for name,row in step.items():
                    activity[name]=max(activity.get(name,0),row["max_norm"])
                    if row["missing"]:raise ValueError(f"Disconnected preflight parameter: {arm} {name}")
            if not activity or any(v<=0 for v in activity.values()):
                raise ValueError(f"Inactive preflight module; inspect before main: {arm}: {activity}")
            if sha256_file(pre/"train"/"final.pt")!=r["final_sha256"]:
                raise ValueError("Preflight checkpoint hash mismatch")
            for target in targets:
                check_eval(pre/"eval"/target["name"]/"report.json",target,3,r["final_sha256"])
        out=args.root/args.phase/arm
        tr=out/"train"
        policy=["--batch-size",str(batch),"--epochs",str(expected["epochs"]),
                "--lr",str(expected["lr"]),"--qv-lr",str(expected["qv_lr"]),
                "--weight-decay",str(expected["weight_decay"]),"--warmup",str(expected["warmup"])]
        limit=["--limit",str(expected["limit"])] if smoke else []
        rpath=tr/"train_report.json"
        final=tr/"final.pt"
        if rpath.exists() and read(rpath)["complete"]:
            r=read(rpath)
            if any(r.get(k)!=v for k,v in expected.items()) or sha256_file(final)!=r["final_sha256"]:
                raise ValueError(f"Completed run identity differs: {tr}")
        else:
            resume=["--resume"] if (tr/"state.pt").exists() else []
            run("train","--variant",arm,"--output",str(tr),*extra,*policy,*limit,*resume)
        for target in targets:
            dest=out/"eval"/target["name"]
            manifest=target["manifest"]
            eval_mode=target.get("mode",mode)
            if (dest/"report.json").exists():
                check_eval(dest/"report.json",target,3 if smoke else None,sha256_file(final))
                continue
            geometry=["--mode",eval_mode,"--window",str(spec.get("window",512)),
                      "--stride",str(spec.get("stride",256))]
            if "semantic_groups" in target:geometry+=["--semantic-groups",target["semantic_groups"]]
            if smoke:geometry+=["--limit","3"]
            run("eval","--checkpoint",str(final),"--manifest",manifest,"--dataset-name",target["name"],
                "--output",str(dest),*geometry)
if __name__=="__main__":main()
