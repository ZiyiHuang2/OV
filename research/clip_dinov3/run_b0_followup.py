"""Evaluate B0 region reranking, candidate recovery, or independent encoder views."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from followup_experiment import SemanticExperiment, select_under_budget
from followup_metrics import Confusion
from followup_protocol import check_view_metrics, load_threshold_lock, load_view_reference, recovery_settings
from followup_views import OUTPUT_BLEND, VIEW_MODES, predict_views
from isaid_protocol import HELD_CLASSES, file_sha256, sample_ids_sha256
from prepare_isaid import CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("rerank", "recover", "views"):
        sub = modes.add_parser(mode)
        for name in ("manifest", "checkpoint", "clip-weights", "dino-weights", "output"):
            sub.add_argument("--" + name, type=Path, required=True)
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--limit", type=int, help="Use the first N validation images for a smoke run")
        if mode != "views":
            sub.add_argument("--topk", type=int, default=3)
            sub.add_argument("--radius", type=int, default=2, help="Region radius in patches")
            sub.add_argument("--affinity", type=float, default=.65, help="Minimum DINO cosine")
    rerank = modes.choices["rerank"]
    rerank.add_argument("--descriptions", type=Path, default=Path(__file__).with_name("followup_prompts.json"))
    rerank.add_argument("--margin", type=float, default=.04, help="B0 cosine margin for ambiguity")
    rerank.add_argument("--weight", type=float, default=.25, help="Weight on the evidence margin")
    rerank.add_argument("--max-regions", type=int, default=32)
    recover = modes.choices["recover"]
    recover.add_argument("--peaks", type=int, default=3, help="Proposal limit per class and image")
    recover.add_argument("--proposal-floor", type=float, default=.15)
    recover.add_argument("--thresholds", type=float, nargs="+")
    recover.add_argument("--fp-budgets", type=float, nargs="+", default=[0., 1., 5., 10.],
                         help="New wrong pixels per 1,000 valid pixels for descriptive matched-budget results")
    recover.add_argument("--threshold-lock", type=Path, help="Evaluate at thresholds fixed on independent proxy data")
    recover.add_argument("--proxy-development-budget", type=float,
                         help="Fit a threshold lock on proxy data under this budget per 1,000 valid pixels")
    views = modes.choices["views"]
    views.add_argument("--window", type=int, default=512)
    views.add_argument("--stride", type=int, default=256)
    views.add_argument("--warmup", type=int, default=2, help="Warmups per mode, on the first image")
    views.add_argument("--reference-whole", type=float, help="Archived whole mIoU in percent")
    views.add_argument("--reference-sliding", type=float, help="Archived sliding mIoU in percent")
    views.add_argument("--endpoint-report", type=Path, help="Archived identity and per-class IoUs for endpoint checks")
    views.add_argument("--reference-tolerance", type=float, default=.02, help="Absolute tolerance in pp")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.mode != "views" and not (args.topk >= 2 and args.radius >= 0 and -1 <= args.affinity <= 1):
        parser.error("Invalid region settings")
    if args.mode == "rerank" and not (
        np.isfinite(args.margin) and args.margin >= 0 and np.isfinite(args.weight)
        and args.weight >= 0 and args.max_regions > 0
    ):
        parser.error("Invalid rerank settings")
    if args.mode == "recover":
        if args.threshold_lock is not None and (args.thresholds is not None or args.proxy_development_budget is not None):
            parser.error("Threshold replay is separate from threshold sweeps and development")
        if args.proxy_development_budget is not None:
            if args.limit is not None or not np.isfinite(args.proxy_development_budget) or args.proxy_development_budget < 0:
                parser.error("Proxy development requires a full development manifest and a finite nonnegative budget")
        args.thresholds = args.thresholds or [.10, .15, .20, .25, .30, .35]
        if not (args.peaks > 0 and -1 <= args.proposal_floor <= 1
                and all(np.isfinite(args.thresholds)) and len(set(args.thresholds)) == len(args.thresholds)
                and all(np.isfinite(args.fp_budgets)) and min(args.fp_budgets) >= 0):
            parser.error("Invalid proposal, threshold or budget settings")
    if args.mode == "views":
        refs = (args.reference_whole, args.reference_sliding)
        if not (0 < args.stride <= args.window and args.warmup >= 0
                and np.isfinite(args.reference_tolerance) and args.reference_tolerance >= 0):
            parser.error("Invalid window, stride, warmup or reference tolerance")
        if args.endpoint_report is not None and (args.limit is not None or any(value is not None for value in refs)):
            parser.error("Endpoint report checks require complete validation and replace the two scalar references")
        if any(value is not None for value in refs):
            if args.limit is not None or any(value is None or not 0 <= value <= 100 for value in refs):
                parser.error("Endpoint checks require both archived scores and the complete validation set")
    return args


def evaluate_views(args, model, text, data, device, seen, reference, reference_sha256=None):
    modes = (*VIEW_MODES, OUTPUT_BLEND)
    confusions = {mode: Confusion(data.classes, seen) for mode in modes}
    times = Counter()
    calls = {mode: Counter() for mode in modes}
    peaks = Counter()
    cuda = device.type == "cuda"
    for index, (image, target, sample_id) in enumerate(data):
        image = image[None].to(device)
        target = target.numpy()
        valid = target != data.ignore_id
        if index == 0:
            for mode in modes:
                for _ in range(args.warmup):
                    logits, _ = predict_views(model, image, text, mode, args.window, args.stride)
                    logits.argmax(1)
                    del logits
        offset = index % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            logits, passes = predict_views(model, image, text, mode, args.window, args.stride)
            prediction = logits.argmax(1)[0]
            if cuda:
                torch.cuda.synchronize(device)
            times[mode] += perf_counter() - start
            if cuda:
                peaks[mode] = max(peaks[mode], torch.cuda.max_memory_allocated(device))
            if not torch.isfinite(logits).all():
                raise ValueError(f"Nonfinite logits in {mode} for {sample_id}")
            calls[mode].update(passes)
            confusions[mode].add(target[valid], prediction.cpu().numpy()[valid])
            del logits, prediction
        progress(index, len(data))

    arms = {mode: {**metric.report(), "mean_ms_per_image": 1000 * times[mode] / len(data),
                   "peak_cuda_allocated_mib": peaks[mode] / (2 ** 20) if cuda else None,
                   "encoder_views_total": dict(calls[mode]),
                   "encoder_views_per_image": {key: count / len(data) for key, count in calls[mode].items()}}
            for mode, metric in confusions.items()}
    checks = check_view_metrics(arms, reference, args.reference_tolerance)
    passed = bool(checks) and all(item["pass"] for item in checks.values())
    return {"arms": arms, "endpoint_checks": checks, "endpoint_checks_passed": passed,
            "endpoints_verified": passed and reference_sha256 is not None,
            "endpoint_reference_sha256": reference_sha256,
            "endpoint_check_scope": "identity_and_per_class" if reference_sha256 else ("scalar_only" if checks else None)}


def progress(index, total):
    if (index + 1) % 100 == 0 or index + 1 == total:
        print(f"Evaluated {index + 1}/{total}", flush=True)


def write_json(path, result):
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_report(output, report, threshold_lock):
    output.mkdir(parents=True, exist_ok=True)
    guard = output / ".report.lock"
    guard.open("x").close()
    try:
        destination = output / "report.json"
        if destination.exists():
            raise FileExistsError("Choose a fresh output directory for each evaluation")
        if threshold_lock is not None:
            write_json(output / "threshold_lock.json", threshold_lock)
        write_json(destination, report)
    finally:
        guard.unlink(missing_ok=True)


@torch.inference_mode()
def main():
    args = parse_args()
    if (args.output / "report.json").exists():
        raise FileExistsError("Choose a fresh output directory for each evaluation")
    # The existing entry point initializes the pinned CLIP/DINO import paths.
    from run import ManifestSplit, PROMPT
    from combination_core import Config
    from combination_model import CSeriesSegmenter

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    data = ManifestSplit(args.manifest, "val", args.limit)
    ids = [row["sample_id"] for row in data.rows]
    if not len(data) or not data.classes or len(set(data.classes)) != len(data.classes) or len(set(ids)) != len(ids):
        raise ValueError("Empty validation split or vocabulary, duplicate samples or duplicate class names")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    if metadata.get("schema") != 2 or metadata["config"]["variant"] != "B0" or metadata["prompt"] != PROMPT:
        raise ValueError("Use a schema-2 B0 checkpoint with its recorded standard prompt")
    seen = metadata["train_classes"]
    held = [c for c in data.classes if c not in seen] if args.mode != "views" else None
    proxy_budget = getattr(args, "proxy_development_budget", None)
    if args.mode != "views" and not (set(seen) < set(data.classes) and args.topk < len(data.classes)):
        raise ValueError("Semantic experiments require a held checkpoint and its complete evaluation vocabulary")
    if args.mode != "views" and set(data.classes) == set(CLASSES):
        if data.classes != CLASSES or data.ignore_id != 255:
            raise ValueError("iSAID expects the audited class order and ignore label 255")
        if proxy_budget is None and set(held) not in [set(names) for names in HELD_CLASSES.values()]:
            raise ValueError("Expected the recorded H1 or H2 training vocabulary for iSAID")
    checkpoint = {"epoch": state.get("epoch"), "steps": state.get("steps"),
                  "seed": metadata.get("seed"), "train_manifest_sha256": metadata["manifest"],
                  "sha256": file_sha256(args.checkpoint)}
    identity = dict(images=len(data), size=metadata["size"], weights=metadata["weights"],
                    checkpoint=checkpoint, train_classes=seen, eval_classes=data.classes, held_classes=held,
                    ignore_id=data.ignore_id, manifest_sha256=file_sha256(args.manifest),
                    sample_ids_sha256=sample_ids_sha256(ids), prompt=PROMPT)
    locked = lock_metadata = settings = None
    reference, reference_sha256 = {}, None
    if args.mode == "views":
        if args.endpoint_report:
            reference, reference_sha256 = load_view_reference(args.endpoint_report, identity, args.window, args.stride)
        elif args.reference_whole is not None:
            reference = {"whole": {"miou_percent": args.reference_whole}, "sliding": {"miou_percent": args.reference_sliding}}
    elif args.mode == "recover":
        settings = recovery_settings(args)
        if args.threshold_lock:
            locked, lock_metadata = load_threshold_lock(args.threshold_lock, identity, ids, settings)

    model = CSeriesSegmenter(args.clip_weights, args.dino_weights, metadata["size"],
                             Config(**metadata["config"]), seen).to(device).eval()
    if metadata["weights"] != model.weight_hashes:
        raise ValueError("Frozen encoder hashes differ from the training metadata")
    model.core.load_state_dict(state["core"], strict=True)
    del state
    text = model.text_features(data.classes)
    if not torch.isfinite(text).all():
        raise ValueError("Nonfinite evaluation text embeddings")
    threshold_lock = None
    if args.mode == "views":
        report = evaluate_views(args, model, text, data, device, seen, reference, reference_sha256)
    else:
        experiment = SemanticExperiment(args, model, text, data.classes, seen, data.ignore_id, locked)
        for index, (image, target, sample_id) in enumerate(data):
            experiment.observe(model, image[None].to(device), text, target.numpy(), sample_id)
            progress(index, len(data))
        report = experiment.report()
        if lock_metadata is not None:
            report["threshold_lock"] = lock_metadata
        if proxy_budget is not None:
            selected = select_under_budget(report["curves"], proxy_budget)
            if any(row is None for rules in selected.values() for row in rules.values()):
                raise ValueError("Proxy development requires valid annotated pixels")
            threshold_lock = {
                "schema": 1, "protocol": "proxy-development", "development": {**identity, "sample_ids": ids},
                "budget_new_wrong_pixels_per_1000_valid": proxy_budget, "recovery_settings": settings,
                "thresholds": {source: {rule: row["threshold"] for rule, row in rules.items()}
                               for source, rules in selected.items()},
            }
            report["generated_threshold_lock"] = "threshold_lock.json"

    report.update(identity, schema=2, mode=args.mode, torch_version=torch.__version__,
                  parameters={key: value for key, value in vars(args).items() if not isinstance(value, Path)})
    publish_report(args.output, report, threshold_lock)
    print(f"Saved {args.output / 'report.json'}", flush=True)
    return 1 if report.get("endpoint_checks") and not report["endpoint_checks_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
