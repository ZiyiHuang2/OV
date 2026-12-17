"""K/E/X training and comparison. Lifecycle adapted from run_nseries.py at f6d170c."""
import argparse
import strategy
from functools import partial
import json
import math
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader

from base import SCHEMA, K_ARMS, legacy, verify, hashes, bank, read
from engine import build, optimize
from intervene import OPTIONS, intervene
from variants import ARMS, E_CONFIGS, factors
from run_nseries import (ManifestData, PROMPTS, train_collate, atomic_save, report,
                         device_rng, seed_everything, schedule, validate, source_identity)
from inference import metrics
from core import cosine, map_grid
from evidence import resize


def train(a, device, source):
    data = ManifestData(a.source_manifest, "train", a.train_limit)
    val = ManifestData(a.source_manifest, "val", a.val_limit)
    vocab = bank(a.arm, data.classes, a.vocab, a.queries, a.parent_vocab)
    meta = legacy.make_meta(a, source, len(data))
    meta.update(save_trajectory=a.save_trajectory,treatment=a.treatment,schema=SCHEMA, next_code=hashes(), vocabulary=vocab, factors=factors(a.arm),
                recipe={k:getattr(a, k) for k in ("queries", "kd", "delta", "bce", "space", "probe_every")})
    budget = meta["steps"]
    model = build(a, device, a.arm, a.rank, a.size)
    text = model.encoder.text_features(data.classes, PROMPTS).detach()
    val_text = model.encoder.text_features(val.classes, PROMPTS).detach()
    auxiliary = None
    if vocab["names"] == data.classes:
        auxiliary = text
    elif vocab["names"]:
        auxiliary = model.encoder.text_features(vocab["names"], PROMPTS).detach()
    opt = strategy.optimizer(model,a)
    step = epoch = cursor = seen = 0
    history = []
    best = None
    best_epoch = None
    accumulated = {"seg":0., "aux":0., "skipped":0}
    frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
    latest = a.output/"latest.pt"
    best_path = a.output/"best.pt"
    pending = a.output/"best.pending.pt"
    def matches_best(path):
        if best is None or not path.exists():
            return False
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return (ck.get("kind") == "eval" and ck.get("meta") == meta and
                ck.get("epoch") == best_epoch and ck.get("source_val_miou") == best)
    if a.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["kind"] != "resume" or state["meta"] != meta:
            raise ValueError("Resume requires identical recipe, source, code and weights")
        strategy.restore(model,state["model"])
        opt.load_state_dict(state["optimizer"])
        step, epoch, cursor, seen, history, best, best_epoch, accumulated = (
              state[k] for k in ("step", "epoch", "cursor", "seen", "history", "best", "best_epoch", "accumulated"))
        torch.set_rng_state(state["rng_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng_cuda"], device)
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
    report(a.output/"recipe.json", meta)
    stop = min(budget, a.max_steps or budget)
    if step >= stop:
        raise ValueError("Already reached stop")
    def save_latest():
        atomic_save(latest, {"kind":"resume", "meta":meta, "model":strategy.export(model), "optimizer":opt.state_dict(),
                 "step":step, "epoch":epoch, "cursor":cursor, "seen":seen, "history":history,
                 "best":best, "best_epoch":best_epoch, "accumulated":accumulated,
                 "rng_cpu":torch.get_rng_state(), "rng_cuda":device_rng(device)})
    # A loadable step-zero checkpoint is present even if the first val/save
    # transaction is interrupted.
    if not a.resume:
        save_latest()
    else:
        path = a.output/"probe.jsonl"
        if path.exists():
            lines = []
            for line in path.read_text().splitlines():
                try:
                    if json.loads(line)["step"] <= step:
                        lines.append(line+"\n")
                except json.JSONDecodeError:
                    break
            path.write_text("".join(lines))
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while step < stop:
        model.train()
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(a.seed+epoch)).tolist()
        loader = DataLoader(data, batch_size=a.batch_size, sampler=order[cursor:],
            num_workers=a.workers, pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(a.seed+epoch),
            collate_fn=partial(strategy.collate, treatment=a.treatment, size=a.size, classes=len(data.classes), ignore=data.ignore,
                           seed=a.seed, epoch=epoch, fraction=a.fraction, max_window=a.window,
                           max_stride=a.stride, augment=a.augment, alignment=getattr(model, "supervise", False)))
        for batch in loader:
            for group in opt.param_groups:
                group["lr"] = group["peak"]*schedule(step, budget, a.warmup)
            vals = optimize(model, batch, text, data.ignore, auxiliary, a, opt, device, step)
            for key in accumulated:
                accumulated[key] += vals[key]
            m = len(batch["ids"])
            cursor += m
            seen += m
            step += 1
            if step <= 3 or step%a.probe_every == 0:
                log = dict(step=step, epoch=epoch+1, lr=opt.param_groups[0]["lr"], **vals)
                print(json.dumps(log, allow_nan=False), flush=True)
                with (a.output/"probe.jsonl").open("a") as f:
                    f.write(json.dumps(log, allow_nan=False)+"\n")
            end_epoch = cursor == len(order)
            if end_epoch:
                epoch += 1
                cursor = 0
                if accumulated["skipped"] == step:
                    raise RuntimeError("All source batches ignored, refusing to select a checkpoint")
                # Best uses only a fixed source-val protocol, never the target set.
                source_val = validate(model, val, val_text, device, a, a.val_mode, (0,))
                m = source_val["miou_percent"]
                if m is None or not math.isfinite(m):
                    raise RuntimeError("Source validation produced no finite mIoU")
                history.append({"epoch":epoch, "step":step, **source_val})
                if a.save_trajectory and epoch in (1,3,5):
                    atomic_save(a.output/f"trajectory-{epoch}.pt",dict(kind="trajectory",meta=meta,
                                model=strategy.export(model),step=step,epoch=epoch,source_val_miou=m))
                improved = best is None or m > best
                if improved:
                    best, best_epoch = m, epoch
                    atomic_save(pending, {"kind":"eval", "meta":meta, "model":strategy.export(model),
                                     "step":step, "epoch":epoch, "source_val_miou":best})
                # Commit latest first; a resume can promote the staged best if
                # the process dies before the atomic rename.
                save_latest()
                if improved:
                    pending.replace(best_path)
                report(a.output/"source_val_history.json", {"history":history, "best_epoch":best_epoch, "best":best})
                print(f"{a.arm} source epoch={epoch} mIoU={m:.4f} best={best:.4f}", flush=True)
                break
            if step%a.save_every == 0 or step == stop:
                save_latest()
            if step == stop:
                break
    if any(p._version != v or p.grad is not None for p, v in frozen):
        raise RuntimeError("Frozen encoder was changed")
    report(a.output/"source_val_history.json", {"history":history, "best_epoch":best_epoch, "best":best})
    report(a.output/"train_report.json", {**meta, "step":step, "epoch":epoch, "seen_images":seen,
           "best_sha256":legacy.sha256_file(best_path) if best is not None else None,
           "complete":step == budget, "best_epoch":best_epoch, "best_source_miou":best,
           "mean_seg":accumulated["seg"]/step, "mean_weighted_aux":accumulated["aux"]/step,
           "skipped":accumulated["skipped"],
           "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
           "seconds_this_invocation":time.perf_counter()-t0,
           "peak_cuda_mib":torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None})


class Native(torch.nn.Module):
    def __init__(self, encoder, size):
        super().__init__()
        self.encoder, self.size = encoder, size

    def encode(self, image, text):
        raw, _, grid = self.encoder(image, self.size)
        with torch.autocast(device_type=text.device.type, enabled=False):
            return {"score":cosine(raw.float(), text.float())*self.encoder.scale, "grid":grid}

    def local_score(self, local, global_, text, box):
        return local["score"]

    def decode(self, state, text, output_size, score=None):
        return resize(map_grid(state["score"] if score is None else score, state["grid"]), output_size)


@torch.no_grad()
def evaluate(a, device, source):
    data = ManifestData(a.manifest, "val", a.limit, hash_rows=True)
    tr = ManifestData(a.source_manifest, "train")
    for key in ("file_name", "sem_seg_file_name"):
        if {(tr.root/r[key]).resolve() for r in tr.rows}&{(data.root/r[key]).resolve() for r in data.rows}:
            raise ValueError("Source/target overlap by path")
    selection = None
    if a.largest:
        from preflight import largest
        selection = largest(data, a.largest, len(read(a.extra)) if a.extra else 0, a.mode)
        report(a.output/"stress_samples.json", selection)
    if a.command == "native":
        enc = legacy.load_encoder(a.dinov3_repo, a.backbone, a.head, a.bpe, a.hashes, tune_qv=False)
        model = Native(enc, a.size).to(device)
        meta = {"arm":"Native", "weights":a.hashes, "size":a.size, "prompts":list(PROMPTS)}
    else:
        state = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        if state["kind"]=="trajectory":
            if not a.trajectory or state["meta"]["schema"]!=SCHEMA or a.command!="eval":
                raise ValueError("Use eval --trajectory for development only")
            state = dict(state,kind="eval")
        elif a.trajectory:
            raise ValueError("Expected trajectory checkpoint")
        meta = verify(state, source, a.source_name, a.hashes, limited=a.limit is not None or a.largest is not None)
        for k in ("window", "stride", "fraction"):
            setattr(a, k, meta[k])
        a.treatment = meta.get("treatment","TS00")
        if a.treatment not in strategy.OPTIONS:
            raise ValueError("Unknown treatment")
        model = build(a, device, meta["arm"], meta["rank"], meta["size"])
        strategy.restore(model,state["model"])
    model.eval()
    text = model.encoder.text_features(data.classes, PROMPTS)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    with intervene(model, meta["arm"], a.intervention):
        if a.command == "diagnose":
            if meta["arm"] not in tuple(legacy.ARMS)+K_ARMS:
                raise ValueError("Stage probes require N or K models")
            from probes import diagnose
            result = diagnose(model, data, text, device, a)
        elif a.binary_threshold is not None or a.regions or a.detail_audit:
            if a.detail_audit and (meta["arm"] not in ("XQ-A", "XQ-R") or len(text) < 2):
                raise ValueError("Detail audit requires XQ-A/R and two or more classes")
            if a.binary_threshold is not None and meta["arm"] not in E_CONFIGS:
                raise ValueError("Independent binary evaluation requires an E or X model")
            from query_eval import evaluate_queries
            result = evaluate_queries(model, data, text, device, a, meta["arm"])
        else:
            result = validate(model, data, text, device, a, a.mode, a.rotations)
    if a.intervention:
        result["module_intervention"] = a.intervention
    if selection:
        result.update(stress_only=True, stress_samples=selection)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        result["reserved_cuda_mib"] = torch.cuda.max_memory_reserved(device)/2**20
        result["peak_cuda_mib"] = torch.cuda.max_memory_allocated(device)/2**20
    result["wall_seconds"] = time.perf_counter()-started
    if a.groups:
        groups = read(a.groups)
        if not groups:
            raise ValueError("Empty group mapping")
        from base import key
        trained = {key(c) for c in source["classes"]+meta.get("vocabulary", {}).get("names", [])}
        if a.command == "native":
            trained = set()
        if trained.intersection(key(c) for c in groups.get("unseen", [])):
            raise ValueError("Unseen group overlaps train/KD concepts")
        declared = {key(c) for c in meta.get("vocabulary", {}).get("heldout", [])}
        if declared and not {key(c) for c in groups.get("unseen", [])} <= declared:
            raise ValueError("Unseen set differs from the frozen heldout vocabulary")
        result.update(metrics(torch.tensor(result["confusion_matrix"]), data.classes, groups))
        for region in ("gt_band", "interior"):
            if region in result:
                result[region].update(metrics(torch.tensor(result[region]["confusion_matrix"]), data.classes, groups))
        result["groups"] = groups
    result.update(schema=SCHEMA, dataset=a.dataset_name, checkpoint_training=meta,
                  next_code=hashes("eval"), eval_classes=data.classes, ignore_id=data.ignore,
                  precision=a.precision, limit=a.limit)
    if a.checkpoint:
        result.update(checkpoint_sha256=legacy.sha256_file(a.checkpoint),
                      checkpoint_step=state["step"], checkpoint_epoch=state["epoch"])
        record = a.checkpoint.with_name("train_report.json")
        result["completed_source_run"] = False
        if record.exists() and meta.get("schema") == SCHEMA:
            log = read(record)
            result["completed_source_run"] = bool(
                log.get("complete") and log.get("step") == meta["steps"]
                and log.get("best_sha256") == result["checkpoint_sha256"]
                and log.get("best_epoch") == state["epoch"]
                and all(log.get(k) == v for k, v in meta.items()))
    result["development_trajectory"] = a.trajectory
    report(a.output/"report.json", result)
    print(a.dataset_name, result["miou_percent"])


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "eval", "diagnose", "native"))
    for n in ("source-manifest", "dinov3-repo", "backbone", "head", "bpe", "output"):
        p.add_argument("--"+n, required=True, type=Path)
    p.add_argument("--source-name", required=True)
    for n in ("backbone", "head", "bpe"):
        p.add_argument("--"+n+"-sha256", required=True)
    p.add_argument("--arm", choices=ARMS)
    for key, value in (("size", 384), ("rank", 64), ("epochs", 5), ("batch-size", 8),
                      ("microbatch-size", 4), ("warmup", 300), ("seed", 42), ("workers", 4),
                      ("window", 512), ("stride", 256), ("save-every", 500)):
        p.add_argument("--"+key, type=int, default=value)
    for key, value in (("lr", 2e-4), ("weight-decay", .01), ("fraction", .5), ("purity", .75)):
        p.add_argument("--"+key, type=float, default=value)
    for key in ("max-steps", "train-limit", "val-limit", "limit"):
        p.add_argument("--"+key, type=int)
    p.set_defaults(lambda_align=.1, exclude_align=["background", "unknown", "unlabeled", "unlabelled"])
    p.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    p.add_argument("--augment", choices=("d4", "none"), default="d4")
    p.add_argument("--val-mode", choices=("whole_plus_slide", "whole", "slide"), default="whole_plus_slide")
    p.add_argument("--mode", choices=("whole_plus_slide", "whole", "slide"), default="whole_plus_slide")
    p.add_argument("--rotations", nargs="+", type=int, default=[0])
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--dataset-name")
    p.add_argument("--vocab", type=Path)
    p.add_argument("--parent-vocab", type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--queries", type=int, default=16)
    p.add_argument("--kd", type=float, default=1.)
    p.add_argument("--delta", type=float, default=.1)
    p.add_argument("--space", type=float, default=1.)
    p.add_argument("--bce", type=float, default=1.)
    p.add_argument("--probe-every", type=int, default=100)
    p.add_argument("--extra", type=Path)
    p.add_argument("--pair", nargs=2)
    p.add_argument("--biases", type=float, nargs="+", default=[-2., -1., 0., 1., 2.])
    p.add_argument("--intervention", choices=OPTIONS)
    p.add_argument("--regions", action="store_true", help="Include GT bands and connected-component recall")
    p.add_argument("--detail-audit", action="store_true", help="Repeat XQ-A/R with detail disabled")
    p.add_argument("--binary-threshold", type=float)
    p.add_argument("--min-alarm-pixels", type=int, default=1)
    p.add_argument("--absent", type=Path)
    p.add_argument("--host-maps", action="store_true")
    p.add_argument("--largest", type=int)
    p.add_argument("--treatment",choices=strategy.OPTIONS,default="TS00")
    p.add_argument("--trajectory",action="store_true")
    p.add_argument("--save-trajectory",action="store_true")
    a = p.parse_args(argv)
    if a.treatment=="spread" and (a.epochs!=5 or a.augment!="d4" or a.window!=512 or a.fraction!=.5):
        p.error("spread requires 5 epochs and standard D4 geometry")
    if a.treatment!="TS00" and (a.command!="train" or a.arm not in (*K_ARMS,*E_CONFIGS)):
        p.error("Treatment only for K/E/X training")
    if a.treatment in ("TS02","TS03") and a.arm=="E04-K1":
        p.error("No separate teacher for E04-K1")
    if a.trajectory and a.command!="eval":
        p.error("Trajectory evaluation only")
    if a.detail_audit and (a.command != "eval" or a.intervention):
        p.error("--detail-audit requires eval without --intervention")
    if a.regions and a.command not in ("eval", "native"):
        p.error("--regions requires eval or native")
    if a.intervention and a.command != "eval":
        p.error("--intervention is eval only")
    if a.largest is not None and (a.command != "diagnose" or a.largest < 1 or a.limit):
        p.error("--largest is for diagnosis only and excludes --limit")
    if a.host_maps and a.command != "diagnose":
        p.error("--host-maps is for diagnosis only")
    if a.binary_threshold is not None:
        if a.command != "eval" or not 0 < a.binary_threshold < 1 or a.min_alarm_pixels < 1:
            p.error("Specify a fixed probability threshold in (0,1) and min pixels >=1 for eval")
    elif (a.absent or a.min_alarm_pixels != 1) and not (a.regions or a.detail_audit):
        p.error("Specify --regions, --detail-audit or --binary-threshold")
    if a.min_alarm_pixels < 1:
        p.error("Alarm pixel count must be positive")
    if not math.isfinite(a.bce) or a.bce < 0:
        p.error("--bce must be finite and nonnegative")
    if a.bce != 1. and (a.command != "train" or a.arm not in E_CONFIGS):
        p.error("--bce is an E training parameter")
    if min(a.size, a.rank, a.epochs, a.batch_size, a.microbatch_size, a.save_every) <= 0 or a.size%16 or a.microbatch_size > a.batch_size:
        p.error("Invalid training dimensions or budget")
    if not (0 < a.fraction <= 1 and 0 < a.purity <= 1 and 0 < a.stride <= a.window and a.lr > 0
            and math.isfinite(a.weight_decay) and a.weight_decay >= 0 and a.warmup >= 0 and a.workers >= 0):
        p.error("Invalid training or geometry policy")
    if any(v is not None and v <= 0 for v in (a.max_steps, a.train_limit, a.val_limit, a.limit)):
        p.error("Limits must be positive")
    if a.command == "train" and (not a.arm or a.manifest or a.checkpoint or a.dataset_name or a.limit is not None):
        p.error("Training uses source data only")
    if any(not math.isfinite(x) or x <= 0 for x in (a.kd, a.delta, a.space, a.probe_every, a.queries, a.lr)) or a.purity <= .5:
        p.error("Invalid weights, interval or purity (required >0.5)")
    if a.command != "train" and (a.arm or a.resume or not(a.manifest and a.dataset_name)
                              or (a.command == "native") != (a.checkpoint is None)
                              or any(v is not None for v in (a.train_limit, a.val_limit, a.max_steps))):
        p.error("Evaluation takes an explicit best checkpoint and target manifest")
    if a.command == "diagnose" and (a.mode == "slide" or a.rotations != [0] or not all(map(math.isfinite, a.biases))):
        p.error("Use whole or whole_plus_slide, rotation 0, finite biases for diagnostics")
    if a.command != "diagnose" and (a.extra or a.pair):
        p.error("Interventions require diagnose")
    if (a.arm == "K3") != (a.parent_vocab is not None):
        p.error("Only K3 requires --parent-vocab with reviewed K2 concepts")
    if a.command == "train" and a.vocab and a.arm not in K_ARMS:
        p.error("Only K arms use auxiliary vocabulary specifications")
    if a.command == "train" and a.groups:
        p.error("Groups are evaluation-only")
    if a.command != "train" and a.vocab:
        p.error("Evaluation uses checkpoint vocabulary provenance")
    if not a.rotations or len(set(a.rotations)) != len(a.rotations) or any(x not in (0, 90, 180, 270) for x in a.rotations):
        p.error("Invalid rotations")
    a.hashes = {n:getattr(a, n+"_sha256").lower() for n in ("backbone", "head", "bpe")}
    if any(len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in a.hashes.values()):
        p.error("SHA256 weights identity required")
    return a


def main(argv=None):
    a = parse(argv)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if a.precision == "bf16":
        if device.type != "cuda":
            raise RuntimeError("Formal BF16 uses a real supported CUDA device")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 unsupported on selected GPU")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise FileExistsError(a.output)
    if a.resume and not (a.output/"latest.pt").exists():
        raise FileNotFoundError("No latest.pt to resume")
    a.output.mkdir(exist_ok=True, parents=True)
    seed_everything(a.seed)
    source = source_identity(a.source_manifest)
    if a.command == "train":
        train(a, device, source)
    else:
        evaluate(a, device, source)


if __name__ == "__main__":
    main()
