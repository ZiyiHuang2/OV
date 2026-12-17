"""Source-only entry point for OV NextGen v1.3.1. No formal training or scheduler submission."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
KE = HERE.parent/"ov_nextgen"
sys.path.insert(0, str(KE))

import torch
import audit
from base import legacy, verify, bank, hashes
from encoder import UPSTREAM_SHA
from train import Native
from nmodel import NModel
from preflight import summarize
from view_probe import observe

FILES = ("SOURCE_MANIFEST", "DINOV3_REPO", "BACKBONE", "HEAD", "BPE")
WEIGHTS = ("backbone", "head", "bpe")
SMOKE = ("K0", "K1", "E00", "E01", "E02-P", "E02", "E03", "E04", "X0", "XQ", "XQ-R", "XQ-A")


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temp.replace(path)


def inspect(env, vocab=None):
    problems = []
    report = dict(torch_version=str(torch.__version__), cuda=torch.cuda.is_available(),
                  gpu=None, errors=problems, training_code=hashes(),
                  pilot_code={p.name: legacy.sha256_file(p) for p in (HERE/"pilot.py", HERE/"view_probe.py")})
    if not report["cuda"]:
        problems.append("CUDA unavailable")
    else:
        report["gpu"] = torch.cuda.get_device_name()
        if not torch.cuda.is_bf16_supported():
            problems.append("BF16 unavailable")
    try:
        report["legacy_commit"] = audit.check()
        root = KE.parents[1]
        for line in (KE/"SHA256SUMS").read_text().splitlines():
            digest, path = line.split("  ", 1)
            if legacy.sha256_file(root/path) != digest:
                raise ValueError("v1.3.1 file mismatch: "+path)
    except (OSError, ValueError) as exc:
        problems.append(str(exc))
    for name in FILES:
        if not env.get(name):
            problems.append("Missing "+name)
        elif not (Path(env[name]).is_dir() if name == "DINOV3_REPO" else Path(env[name]).is_file()):
            problems.append("Unavailable "+name)
    if not env.get("SOURCE_NAME"):
        problems.append("Missing SOURCE_NAME")
    repo = env.get("DINOV3_REPO")
    if repo and Path(repo).is_dir():
        try:
            def git(*args):
                return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()
            if git("rev-parse", "HEAD") != UPSTREAM_SHA or git("status", "--porcelain", "--untracked-files=no"):
                problems.append("DINOv3 revision or tracked files differ")
        except (OSError, subprocess.CalledProcessError) as exc:
            problems.append(str(exc))
    report["weights"] = {}
    for name in WEIGHTS:
        sha = env.get(name.upper()+"_SHA256", "").lower()
        if not re.fullmatch("[0-9a-f]{64}", sha):
            problems.append("Missing or invalid "+name.upper()+"_SHA256")
        elif Path(env.get(name.upper(), "")).is_file():
            actual = legacy.sha256_file(env[name.upper()])
            if actual != sha:
                problems.append("SHA256 mismatch for "+name)
            report["weights"][name] = actual
    manifest = env.get("SOURCE_MANIFEST")
    if manifest and Path(manifest).is_file():
        try:
            source = legacy.source_identity(manifest)
            report.update(source=source, source_name=env.get("SOURCE_NAME"))
            report["historical_counts_match"] = (source["train_images"], source["val_images"],
                                                   len(source["classes"])) == (88754, 4700, 35)
            for split in ("train", "val"):
                data = legacy.ManifestData(manifest, split)
                for i in sorted({0, len(data)//2, len(data)-1}):
                    data[i]
            if vocab:
                report["K2"] = bank("K2", source["classes"], vocab, 16)
        except (ValueError, TypeError, IndexError, OSError, KeyError) as exc:
            problems.append("Source/vocabulary: "+str(exc))
    report["ok"] = not problems
    return report


def observation(env, check, path, count, device, precision, checkpoint=None):
    legacy.seed_everything(42)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    source = check["source"]
    inputs = [env[k] for k in ("DINOV3_REPO", "BACKBONE", "HEAD", "BPE")]
    state = None
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        m = verify(state, source, env["SOURCE_NAME"], check["weights"])
        if (m["arm"] != "N00" or m["schema"] != legacy.SCHEMA or m["size"] != 384
                or m["fraction"] != .5 or m["window"] != 512):
            raise ValueError("Expected a full-source N00 384 checkpoint, fraction .5, window 512")
    enc = legacy.load_encoder(*inputs, check["weights"], tune_qv=False)
    if state is not None:
        model = NModel(enc, "N00", m["size"], m["rank"])
        model.restore(state["model"])
    else:
        model = Native(enc, 384)
    model.to(device).eval()
    data = legacy.ManifestData(env["SOURCE_MANIFEST"], "val", hash_rows=True)
    text = model.encoder.text_features(data.classes, legacy.PROMPTS)
    start = time.monotonic()
    result = observe(model, data, text, device, count, 42, precision)
    result.update(model="N00" if checkpoint else "Native",
                  checkpoint_sha256=legacy.sha256_file(checkpoint) if checkpoint else None,
                  weights=check["weights"], source_manifest=source["manifest"],
                  source_vocab=source["val_vocab"], elapsed_s=time.monotonic()-start,
                  peak_cuda_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None)
    write(path, result)
    return result


def plan(stage, vocab=None):
    if stage == "smoke":
        return [(arm, arm, 1, 5) for arm in SMOKE+(("K2",) if vocab else ())]
    if stage == "kd":
        return [(f"{arm}_kd{weight}", arm, weight, 400)
                for arm in (("K1", "K2") if vocab else ("K1",)) for weight in (1, 5, 10)]
    if stage == "space":
        return [(arm, arm, 1, 400) for arm in ("X0", "XQ", "XQ-R", "XQ-A")]
    raise ValueError(stage)


def pilots(args, env, check):
    if not check["historical_counts_match"]:
        raise ValueError("Source counts differ from the requested 88754/4700/35 experiment")
    results = []
    for tag, arm, weight, steps in plan(args.stage, args.k2_vocab):
        out = args.out/tag
        cmd = ["bash", str(KE/"run.sh"), "train", "--arm", arm, "--output", str(out),
               "--kd", str(weight), "--max-steps", str(steps), "--probe-every", "1" if steps==5 else "25",
               "--microbatch-size", str(args.microbatch)]
        if arm == "K2":
            cmd.extend(["--vocab", str(args.k2_vocab)])
        print(f"{tag}  {steps} steps", flush=True)
        with (args.out/(tag+".log")).open("x") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        r = json.loads((out/"train_report.json").read_text())
        if (r["step"] != steps or r["complete"] or r["skipped"] or r["source"] != check["source"]
                or r["next_code"] != check["training_code"] or r["weights"] != check["weights"]
                or r["arm"] != arm or r["recipe"]["kd"] != weight):
            raise RuntimeError("Incomplete, skipped, or mismatched pilot: "+tag)
        if arm == "K2" and r["vocabulary"] != check["K2"]:
            raise RuntimeError("Vocabulary changed during pilot")
        entry = summarize(out, 0 if steps == 5 else 300)
        entry["seconds_per_step_including_probes"] = r["seconds_this_invocation"]/steps
        results.append(entry)
        write(args.out/"summary.json", results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "observe", "smoke", "kd", "space"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n00", type=Path)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--microbatch", choices=(1, 2, 4), type=int, default=4)
    parser.add_argument("--k2-vocab", type=Path)
    a = parser.parse_args(argv)
    if a.n00 and a.stage != "observe":
        parser.error("--n00 is only used by observe")
    if a.k2_vocab and a.stage not in ("check", "smoke", "kd"):
        parser.error("K2 vocabulary is not used in this stage")
    if a.samples < 1:
        parser.error("Positive sample count required")
    a.out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    check = inspect(env, a.k2_vocab)
    write(a.out/"environment.json", check)
    if not check["ok"]:
        print("\n".join(check["errors"]), file=sys.stderr)
        return 2
    if a.stage == "observe":
        result = observation(env, check, a.out/"observation.json", a.samples, torch.device("cuda"),
                             "bf16", a.n00)
        for name, group in result["comparisons"].items():
            print(name, "pixels", group["all"]["pixels"], "delta mIoU pp", group["all"]["miou_delta_pp"])
    elif a.stage != "check":
        pilots(a, env, check)
    print("Completed", a.stage, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
