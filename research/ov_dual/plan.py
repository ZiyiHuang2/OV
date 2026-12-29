"""Print one shell command only. Run from the ov_mseries workspace."""
import argparse
import json
from pathlib import Path
import shlex
import sys


def command(root, variant, stop, resume, seed, split=None, target=None, mode="T0", phrases=None, side="dino"):
    if (variant.startswith("S")) != bool(split):
        raise ValueError("Specify --split H1 or H2 only for S arms")
    if target and resume:
        raise ValueError("Cannot resume evaluation")
    if not target and (mode != "T0" or phrases or side != "dino"):
        raise ValueError("Text interventions require --target")
    if (mode not in ("repeat", "T0")) != bool(phrases) or (side=="clip" and variant!="V2"):
        raise ValueError("Check phrase file and text side")
    region = variant in ("R0", "R1")
    if region and (not target or mode != "T0"):
        raise ValueError("R0/R1 are evaluation only; specify --target with T0")
    research = root / "OV/research"
    script = research / "ov_dual/run_dual.py"
    output = root / "runs/paired_v1" / f"{variant}-seed{seed}"
    if split:
        output = output / split
    if target:
        checkpoint = output/"checkpoints"/f"step-{stop:07d}.pt"
        output = root/"runs/paired_eval"/output.relative_to(root/"runs/paired_v1")/str(stop)/side/mode/target
    config = json.loads((root / "q/weights.json").read_text())
    if region:
        checkpoint = root/"weights"/config["head_file"]
        output = root/"runs/paired_eval"/variant/"native"/target
    args = [sys.executable, str(script), "eval" if target else "train",
            "--source-name", "COCO-Stuff41", "--source-manifest", str(root/"data/coco41/manifest.json"),
            "--dinov3-repo", str(root/"dinov3"), "--output", str(output)]
    for role in ("backbone", "head", "bpe"):
        args.extend(["--"+role, str(root/"weights"/config[role+"_file"]),
                     "--"+role+"-sha256", config[role+"_sha256"]])
    args.extend(["--variant", variant])
    if split:
        args.extend(["--split", split, "--rs-manifest", str(root/"data/isaid/manifest.json")])
    if target:
        manifest = json.loads((root/"q/targets.json").read_text())["targets"][target]["manifest"]
        args.extend(["--checkpoint", str(checkpoint), "--manifest", manifest, "--dataset-name", target,
                     "--text-mode", mode, "--text-side", side])
        if phrases:
            args.extend(["--phrases", str(phrases)])
    else:
        args.extend(["--arm", "A04-P10"])
    if variant in ("V1", "V2", "V3", "R1"):
        args.extend(["--clip-weights", str(root/"weights/cseries/ViT-B-16.pt")])
    args.extend(("--tune frozen --prompt-set cafe10 --upsampler guided --decode-resolution grid4 "
                 "--size 384 --rank 64 --precision bf16 --augment none --batch-size 8 --steps 55475 "
                 "--warmup 300 --lr 0.0002 --weight-decay 0.01 --save-every 500 --eval-every 5000").split())
    args.extend(["--max-steps", str(stop), "--seed", str(seed)])
    if resume:
        args.append("--resume")
    return shlex.join(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["V0", "Vcap", "V1", "V2", "V3", "R0", "R1", "S0", "S1", "S1a", "S2"])
    parser.add_argument("--stop", type=int, choices=[20, 5000, 15000, 55475], default=5000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["H1", "H2"])
    parser.add_argument("--target")
    parser.add_argument("--mode", choices=["T0","repeat","T1","T2","T3","T4","T5"], default="T0")
    parser.add_argument("--phrases", type=Path)
    parser.add_argument("--side", choices=["dino","clip"], default="dino")
    opts = parser.parse_args()
    from compare_matrix import DOMAINS
    targets = DOMAINS if opts.target == "nine" else [opts.target]
    for target in targets:
        print(command(Path.cwd(), opts.variant, opts.stop, opts.resume, opts.seed, opts.split,
                      target, opts.mode, opts.phrases, opts.side))
