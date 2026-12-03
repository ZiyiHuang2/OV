"""Train M-series v2 on a prepared source manifest; direct transfer using existing metrics.

Source manifests follow ov_transfer's existing train/val/class-file schema.
No target-data training or target-dependent checkpoint selection.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from next_core import ARMS
from next_model import NextModel
from anyup_backend import load_anyup
from text_bank import PROMPTS, SINGLE, build_text_bank
from data import ManifestData
from encoder import load_encoder, sha256_file
from inference import infer, metrics
from run_transfer import atomic_save, report, seed_everything, device_rng, schedule, code_identity

SCHEMA = "mseries-v2-2"


def identity(args):
    src = ManifestData(args.source_manifest, "train")
    return {"name": args.source_name, "manifest_sha256": src.manifest_sha256,
            "vocab_sha256": src.vocab_sha256, "classes": src.classes,
            "train_images": len(src), "ignore_id": src.ignore}


def code_hashes():
    new = Path(__file__).resolve().parent
    return {"legacy": code_identity(),
            "next": {p.name: sha256_file(p) for p in sorted(new.glob("*.py"))
                     if not p.name.startswith("test_")}}


def collate_train(batch, size):
    images, labels, ids, _ = zip(*batch)
    # Natural imagery need not share the same source dimensions.
    rgb = torch.stack([F.interpolate(im[None].float(), (size, size), mode="bilinear",
                                      align_corners=False, antialias=True)[0] for im in images])
    labels = torch.stack([F.interpolate(y[None, None].float(), (size, size),
                                         mode="nearest")[0, 0].long() for y in labels])
    return rgb, labels, ids


def augment_d4(images, labels):
    # The same dihedral transform is applied to each image/mask pair.
    # Use the recorded main-process RNG, not worker RNG, for exact resumption.
    transforms = torch.randint(8, (len(images),)).tolist()
    def apply(x, code):
        x = torch.rot90(x, code % 4, (-2, -1))
        return x.flip(-1) if code >= 4 else x
    return (torch.stack([apply(x,c) for x,c in zip(images,transforms)]),
            torch.stack([apply(y,c) for y,c in zip(labels,transforms)]))


def training_meta(args):
    return {"schema": SCHEMA, "arm": args.arm, "tune": args.tune,
            "source": identity(args), "weights": args.hashes,
            "prompts": list(args.prompts), "descriptions_sha256": args.descriptions_hash,
            "upsampler": args.upsampler, "anyup_identity": args.anyup_identity,
            "decode_resolution": args.decode_resolution, "precision": args.precision,
            "augment": args.augment,
            "code": code_hashes(), "size": args.size, "rank": args.rank,
            "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size,
            "lr": args.lr, "qv_lr": args.qv_lr, "weight_decay": args.weight_decay,
            "warmup": args.warmup, "limit": args.limit}


def train(args, model, data, bank, meta, device):
    model.train()
    head = list(model.head.parameters())
    tail = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": head, "lr": args.lr}]
    if tail:
        groups.append({"params": tail, "lr": args.qv_lr})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    state_path = args.output/"state.pt"
    step = seen = epoch = cursor = 0
    loss_sum = 0.
    frozen = [(p, p._version) for p in model.encoder.parameters() if not p.requires_grad]
    phases = [{"start": 0, "end": args.steps, "lr_scale": 1.}]
    if args.resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            previous = state["meta"]
            extending = getattr(args, "extend", False)
            same_recipe = {k:v for k,v in previous.items() if k != "steps"} == {
                k:v for k,v in meta.items() if k != "steps"}
            if not (extending and same_recipe and state["step"] == previous["steps"] < args.steps):
                raise ValueError("Resume mismatch; extension requires completed prior budget and identical recipe")
        elif getattr(args, "extend", False):
            raise ValueError("Extension requires a larger planned step count")
        phases = state["phases"]
        if getattr(args, "extend", False):
            phases = [*phases, {"start": state["step"], "end": args.steps,
                                 "lr_scale": args.extend_lr_scale}]
        model.restore(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, seen, epoch, cursor, loss_sum = (state[k] for k in
                                               ("step", "seen", "epoch", "cursor", "loss_sum"))
        torch.set_rng_state(state["rng_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng_cuda"], device)
    stop = min(args.steps, args.max_steps or args.steps)
    if step >= stop:
        raise ValueError("Checkpoint already at requested stop")
    def save_state():
        atomic_save(state_path, {"kind": "resume", "meta": meta, "model": model.export(),
                    "optimizer": opt.state_dict(), "step": step, "seen": seen,
                    "epoch": epoch, "cursor": cursor, "loss_sum": loss_sum, "phases": phases,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": device_rng(device)})
    def save_eval(path):
        atomic_save(path, {"kind": "eval", "meta": meta, "model": model.export(),
                           "step": step, "seen": seen, "phases": phases})
    phase = phases[-1]
    precision = getattr(args, "precision", "fp32")
    augment = getattr(args, "augment", "none")
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while step < stop:
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        loader = DataLoader(data, batch_size=args.batch_size, sampler=order[cursor:],
                            num_workers=args.workers, pin_memory=device.type=="cuda",
                            collate_fn=partial(collate_train, size=args.size),
                            generator=torch.Generator().manual_seed(args.seed+epoch))
        for images, labels, ids in loader:
            if augment == "d4":
                images, labels = augment_d4(images, labels)
            images, labels = images.to(device), labels.to(device)
            if not (labels != data.ignore).any():
                raise ValueError(f"Fully ignored batch: {ids}")
            factor = phase["lr_scale"] * schedule(
                step-phase["start"], phase["end"]-phase["start"], args.warmup)
            for group, lr in zip(opt.param_groups, (args.lr, args.qv_lr)):
                group["lr"] = lr*factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision=="bf16"):
                logits = model(images, bank)["logits"]
            loss = F.cross_entropy(logits.float(), labels, ignore_index=data.ignore)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss: {ids}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head+tail, 1., error_if_nonfinite=True)
            if step < 3:
                missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
                if missing:
                    raise RuntimeError(f"Disconnected trainable parameters: {missing}")
                if tail and not any(p.grad.abs().max() > 0 for p in tail):
                    raise RuntimeError("Tail adaptations received no gradient")
            opt.step()
            step += 1
            cursor += len(images)
            seen += len(images)
            loss_sum += float(loss.detach())
            if cursor == len(order):
                epoch += 1
                cursor = 0
            if step % 100 == 0 or step <= 3:
                print(f"step={step}/{args.steps} loss={float(loss):.6f}", flush=True)
            snapshot = step % getattr(args, "eval_every", 10000) == 0 or step == stop
            if step % args.save_every == 0 or snapshot:
                save_state()
            if snapshot:
                snapshots = args.output / "checkpoints"
                snapshots.mkdir(exist_ok=True)
                save_eval(snapshots / f"step-{step:07d}.pt")
            if step == stop:
                break
    if any(p._version != version or p.grad is not None for p, version in frozen):
        raise RuntimeError("Frozen visual/text parameters changed")
    complete = step == args.steps
    final = args.output/"final.pt"
    if complete:
        save_eval(final)
    report(args.output/"train_report.json", {**meta, "step": step, "planned_updates": args.steps,
           "seen_images": seen, "complete": complete, "mean_loss": loss_sum/step, "phases": phases,
           "final_sha256": sha256_file(final) if complete else None,
           "trainable_parameters": sum(p.numel() for p in head+tail),
           "seconds_this_invocation": time.perf_counter()-start,
           "peak_cuda_mib": torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None})


def check_disjoint(source, target):
    # Path identity guard for prepared manifests; not a claim of pixel-level deduplication.
    s = json.loads(source.read_text())
    t = json.loads(target.read_text())
    for key in ("file_name", "sem_seg_file_name"):
        train_files = {(source.parent/r[key]).resolve() for r in s["train"]}
        val_files = {(target.parent/r[key]).resolve() for r in t["val"]}
        if train_files & val_files:
            raise ValueError(f"Training and evaluation share {key}")


@torch.no_grad()
def evaluate(args, model, data, bank, state, device):
    model.eval()
    k = len(data.classes)
    confusion = torch.zeros((k, k), dtype=torch.long, device=device)
    prompt = bank[0]
    sample = hashlib.sha256()
    content = hashlib.sha256()
    times = []
    for images, labels, ids, digests in DataLoader(data, batch_size=1, num_workers=args.workers):
        images, labels = images.to(device), labels.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.precision=="bf16"):
            pred_logits = infer(lambda im, _: model(im, bank)["logits"].float(), images, prompt,
                                args.mode, args.window, args.stride, args.rotations)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter()-start)
        if not torch.isfinite(pred_logits).all():
            raise RuntimeError(f"Nonfinite scores: {ids}")
        pred = pred_logits.argmax(1)
        valid = labels != data.ignore
        confusion += torch.bincount(labels[valid]*k+pred[valid], minlength=k*k).reshape(k,k)
        sample.update((ids[0]+"\n").encode())
        content.update(bytes.fromhex(digests[0]))
    result = {"schema": SCHEMA, "dataset": args.dataset_name, "source": identity(args),
              "checkpoint_training": state["meta"], "checkpoint_step": state["step"],
              "training_phases": state["phases"], "precision": args.precision,
              "decode_resolution": args.decode_resolution,
              "checkpoint_sha256": sha256_file(args.checkpoint),
              "manifest_sha256": data.manifest_sha256, "vocab_sha256": data.vocab_sha256,
              "ordered_ids_sha256": sample.hexdigest(), "target_data_sha256": content.hexdigest(),
              "images": len(data), "eval_classes": data.classes, "ignore_id": data.ignore,
              "size": args.size, "prompts": list(args.prompts),
              "descriptions_sha256": args.descriptions_hash,
              "mode": args.mode, "window": args.window, "stride": args.stride,
              "rotations": args.rotations, "limit": args.limit,
              "ms_per_image": 1000*sum(times)/len(times),
              **metrics(confusion.cpu(), data.classes)}
    report(args.output/"report.json", result)
    print(f"{args.dataset_name}: {result['miou_percent']} mIoU", flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "eval"))
    for name in ("source-manifest", "dinov3-repo", "backbone", "head", "bpe", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--source-name", required=True)
    for name in ("backbone", "head", "bpe"):
        p.add_argument("--"+name+"-sha256", required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--tune", choices=("frozen", "tail-qv"), default="frozen")
    p.add_argument("--prompt-set", choices=("cafe10", "single"), default="cafe10")
    p.add_argument("--descriptions", type=Path)
    p.add_argument("--upsampler", choices=("guided", "anyup"), default="guided")
    p.add_argument("--decode-resolution", choices=("grid4", "full"), default="grid4")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--augment", choices=("none", "d4"), default="none")
    p.add_argument("--anyup-repo", type=Path)
    p.add_argument("--anyup-commit")
    p.add_argument("--anyup-weights", type=Path)
    p.add_argument("--anyup-sha256")
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--qv-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=10000)
    p.add_argument("--extend", action="store_true", help="Resume a completed budget using a new LR phase")
    p.add_argument("--extend-lr-scale", type=float, default=.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--dataset-name")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--mode", choices=("whole", "slide", "whole_plus_slide"), default="whole")
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--rotations", nargs="+", type=int, default=[0])
    a = p.parse_args(argv)
    if a.size <= 0 or a.size % 16 or min(a.steps, a.batch_size, a.rank, a.save_every, a.eval_every) <= 0:
        p.error("Invalid training size or budget")
    if min(a.lr, a.qv_lr) <= 0 or a.weight_decay < 0 or a.warmup < 0 or a.workers < 0:
        p.error("Invalid training policy")
    if (a.limit is not None and a.limit <= 0) or (a.max_steps is not None and a.max_steps <= 0):
        p.error("Invalid smoke/stop limit")
    if not 0 < a.extend_lr_scale <= 1 or (a.extend and (not a.resume or a.command != "train")):
        p.error("Extension requires training --resume and an LR scale in (0,1]")
    if a.command == "train" and (not a.arm or a.manifest or a.checkpoint or a.dataset_name):
        p.error("Training requires --arm and source-only inputs")
    if a.command == "train" and a.decode_resolution == "full" and a.arm not in ("M04","M05"):
        p.error("Full-resolution decoding is supported only by M04/M05")
    if a.command == "eval" and (not a.checkpoint or not a.manifest or not a.dataset_name or a.resume or a.arm):
        p.error("Evaluation requires checkpoint, manifest and dataset name, not an arm")
    if not 0 < a.stride <= a.window or not a.rotations or len(set(a.rotations)) != len(a.rotations) or any(
            x not in (0,90,180,270) for x in a.rotations):
        p.error("Invalid inference geometry")
    a.hashes = {x:getattr(a,x+"_sha256").lower() for x in ("backbone","head","bpe")}
    if any(len(h)!=64 or any(c not in "0123456789abcdef" for c in h) for h in a.hashes.values()):
        p.error("Expected SHA256 values required")
    anyup_fields = (a.anyup_repo,a.anyup_commit,a.anyup_weights,a.anyup_sha256)
    if a.upsampler == "anyup":
        if not all(anyup_fields) or len(a.anyup_commit)!=40 or len(a.anyup_sha256)!=64:
            p.error("AnyUp requires a pinned local checkout and checkpoint SHA256")
        a.anyup_identity = {"commit": a.anyup_commit, "weights": a.anyup_sha256.lower()}
    else:
        if any(anyup_fields):
            p.error("AnyUp arguments require --upsampler anyup")
        a.anyup_identity = None
    a.prompts = PROMPTS if a.prompt_set == "cafe10" else SINGLE
    a.descriptions_hash = sha256_file(a.descriptions) if a.descriptions else None
    return a


def main():
    a = parse()
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if a.precision == "bf16":
        if device.type != "cuda":
            raise ValueError("Formal bf16 requires a supported CUDA device")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("BF16 requested but unsupported")
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True, exist_ok=True)
    seed_everything(a.seed)
    state = None
    if a.command == "eval":
        check_disjoint(a.source_manifest, a.manifest)
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        m = state["meta"]
        if state["kind"] != "eval" or m["schema"] != SCHEMA or m["weights"] != a.hashes or (
                m["source"] != identity(a) or m["code"] != code_hashes() or m["prompts"] != list(a.prompts)
                or m["upsampler"] != a.upsampler or m["anyup_identity"] != a.anyup_identity
                or m["decode_resolution"] != a.decode_resolution
                or m["descriptions_sha256"] != a.descriptions_hash):
            raise ValueError("Checkpoint identity mismatch")
        if m["limit"] is not None and a.limit is None:
            raise ValueError("Smoke checkpoint cannot produce unrestricted evaluation")
        a.arm, a.tune, a.rank = m["arm"], m["tune"], m["rank"]
    if a.descriptions and a.arm != "M06":
        raise ValueError("Descriptive prototypes are supported only by M06")
    encoder = load_encoder(a.dinov3_repo, a.backbone, a.head, a.bpe, a.hashes, tune_qv=False)
    anyup = (load_anyup(a.anyup_repo,a.anyup_commit,a.anyup_weights,a.anyup_sha256)
             if a.upsampler == "anyup" else None)
    torch.manual_seed(a.seed)
    model = NextModel(encoder, a.arm, a.rank, a.size, a.tune, anyup=anyup,
                      decode_resolution=a.decode_resolution).to(device)
    if state:
        model.restore(state["model"])
    data = ManifestData(a.source_manifest if a.command=="train" else a.manifest,
                        "train" if a.command=="train" else "val", a.limit,
                        hash_rows=a.command=="eval")
    descriptions = json.loads(a.descriptions.read_text()) if a.descriptions else None
    bank = build_text_bank(model.encoder, data.classes, a.prompts, descriptions,
                           require_descriptions=a.arm=="M06" and a.limit is None)
    if a.command == "train":
        train(a, model, data, bank, training_meta(a), device)
    else:
        evaluate(a, model, data, bank, state, device)


if __name__ == "__main__":
    main()
