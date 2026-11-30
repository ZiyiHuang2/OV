"""Evaluate B0 region reranking, candidate recovery, or independent encoder views."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from followup_metrics import Confusion, LabeledImage, per_class
from followup_semantic import (
    RECOVERY_RULES, RERANK_ARMS, build_competitions, build_recovery_candidates,
    clip_with_clear_readout, prepare_recovery_writes, recover_prediction, rerank_predictions,
)
from followup_views import VIEW_MODES, b0_scores, predict_views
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
    recover.add_argument("--thresholds", type=float, nargs="+", default=[.10, .15, .20, .25, .30, .35])
    recover.add_argument("--fp-budgets", type=float, nargs="+", default=[0., 1., 5., 10.],
                         help="New wrong pixels per 1,000 valid pixels for descriptive matched-budget results")
    views = modes.choices["views"]
    views.add_argument("--window", type=int, default=512)
    views.add_argument("--stride", type=int, default=256)
    views.add_argument("--warmup", type=int, default=2, help="Warmups per mode, on the first image")
    views.add_argument("--reference-whole", type=float, help="Archived whole mIoU in percent")
    views.add_argument("--reference-sliding", type=float, help="Archived sliding mIoU in percent")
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
    if args.mode == "recover" and not (
        args.peaks > 0 and -1 <= args.proposal_floor <= 1
        and all(np.isfinite(args.thresholds)) and len(set(args.thresholds)) == len(args.thresholds)
        and all(np.isfinite(args.fp_budgets)) and min(args.fp_budgets) >= 0
    ):
        parser.error("Invalid proposal, threshold or budget settings")
    if args.mode == "views":
        refs = (args.reference_whole, args.reference_sliding)
        if not (0 < args.stride <= args.window and args.warmup >= 0 and args.reference_tolerance >= 0):
            parser.error("Invalid window, stride, warmup or reference tolerance")
        if any(value is not None for value in refs):
            if args.limit is not None or any(value is None or not 0 <= value <= 100 for value in refs):
                parser.error("Endpoint checks require both archived scores and the complete validation set")
    return args


def get_text_bank(model, classes, path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    templates = tuple(spec["templates"])
    if not templates or len(set(templates)) != len(templates) or any(t.count("{}") != 1 for t in templates):
        raise ValueError("Descriptions require distinct templates with one {} placeholder each")
    ordinary = spec["ordinary"]
    if any(not isinstance(ordinary.get(c), str) or not ordinary[c].strip() for c in classes):
        raise ValueError("Descriptions require an ordinary entry for every validation class")
    fixed = model.text_features([ordinary[c] for c in classes], templates).cpu().numpy()
    pairs = spec["competitive"]
    ids = {name: index for index, name in enumerate(classes)}
    directional = {}
    for category, rivals in pairs.items():
        if category not in ids:
            raise ValueError(f"Unknown category in competitive descriptions: {category}")
        for rival, caption in rivals.items():
            if (rival == category or rival not in ids or category not in pairs.get(rival, {})
                    or not isinstance(caption, str) or not caption.strip()):
                raise ValueError(f"Expected two valid descriptions for {category!r} and {rival!r}")
            directional[(ids[category], ids[rival])] = caption
    if not directional:
        raise ValueError("Provide at least one pair of competitive descriptions")
    embeddings = model.text_features(list(directional.values()), templates).cpu().numpy()
    return fixed, dict(zip(directional, embeddings)), {
        "descriptions_sha256": file_sha256(path), "templates": templates,
        "directed_pairs": [[classes[a], classes[b]] for a, b in directional],
    }


def extract_semantics(model, image, text):
    rgb = model.resize_rgb(image)
    clip, clear = clip_with_clear_readout(model, rgb)
    dino = model.dino_tokens(rgb)
    side = model.size // 16
    coarse = b0_scores(model, clip, dino, text, (side, side))
    dense = F.interpolate(coarse, image.shape[-2:], mode="bilinear", align_corners=False)
    scale = model.clip.logit_scale.exp().float()
    return (coarse[0].permute(1, 2, 0).div(scale).cpu().numpy(),
            dense[0].permute(1, 2, 0).cpu().numpy(),
            clear[0].reshape(side, side, -1).cpu().numpy(),
            F.normalize(dino[0], dim=-1).reshape(side, side, -1).cpu().numpy(), float(scale))


class SemanticExperiment:
    def __init__(self, args, model, text, classes, seen, ignore):
        self.args, self.classes, self.ignore = args, classes, ignore
        self.baseline = Confusion(classes, seen)
        self.coverage = per_class(classes)
        self.totals = Counter()
        self.text_metadata = {}
        if args.mode == "rerank":
            self.ordinary, self.competitive, self.text_metadata = get_text_bank(model, classes, args.descriptions)
            keys = RERANK_ARMS
        else:
            self.text = text.cpu().numpy()
            keys = [(rule, t) for rule in RECOVERY_RULES for t in sorted(args.thresholds)]
        self.confusions = {key: Confusion(classes, seen) for key in keys}
        self.change_counts = {key: Counter() for key in keys}
        self.object_counts = {key: per_class(classes) for key in keys}

    def observe(self, model, image, text, target):
        args = self.args
        coarse, dense, clear, dino, scale = extract_semantics(model, image, text)
        base = dense.argmax(-1)
        labeled = LabeledImage(target, self.ignore, base)
        self.totals.update(valid_pixels=int(labeled.valid.sum()), objects=len(labeled.sizes))
        self.baseline.add(labeled.truth, base[labeled.valid])

        if args.mode == "rerank":
            owners, groups = build_competitions(coarse, dino, args.topk, args.margin,
                                                args.radius, args.affinity, args.max_regions)
            predictions, pixel_owners = rerank_predictions(
                dense, clear, owners, groups, self.ordinary, self.competitive, args.weight * scale,
            )
            spatial = pixel_owners >= 0
            covered = spatial & labeled.valid
            legal = np.zeros_like(spatial)
            if groups:
                allow = np.zeros((len(groups), len(self.classes)), dtype=bool)
                paired = np.zeros_like(allow)
                for index, group in enumerate(groups):
                    allow[index, list(group.candidates)] = True
                    leader, *rivals = group.candidates
                    for rival in rivals:
                        paired[index, rival] = (rival, leader) in self.competitive
                legal[covered] = allow[pixel_owners[covered], target[covered]]
                self.totals.update(pixels_with_paired_comparison=int(paired[pixel_owners[covered]].any(1).sum()))
            self.totals.update(proposed_regions=len(groups))
            for name, prediction in predictions.items():
                self.record(name, prediction, labeled)
        else:
            proposals = build_recovery_candidates(clear @ self.text.T, coarse, dino, args.topk,
                                                  args.radius, args.affinity, args.peaks, args.proposal_floor)
            spatial = np.zeros_like(base, dtype=bool)
            legal = np.zeros_like(spatial)
            writes = prepare_recovery_writes(proposals, target.shape)
            for write in writes:
                spatial[write.bounds] |= write.mask
                legal[write.bounds] |= write.mask & (target[write.bounds] == write.candidate.category)
            self.totals.update(proposed_regions=len(proposals),
                               proposals_without_outer_ring=sum(not c.has_outer_ring for c in proposals))
            for rule, threshold in self.confusions:
                prediction, ownership = recover_prediction(base, writes, rule, threshold)
                self.record((rule, threshold), prediction, labeled, ownership)
        labeled.coverage(spatial, legal, self.classes, self.coverage)

    def record(self, key, prediction, labeled, owners=None):
        self.confusions[key].add(labeled.truth, prediction[labeled.valid])
        labeled.changes(prediction, self.change_counts[key], self.object_counts[key], self.classes, owners)

    def row(self, key):
        return {**self.confusions[key].report(), **self.change_counts[key],
                "object_changes_by_class": self.object_counts[key]}

    def report(self):
        result = {"baseline": self.baseline.report(), "diagnostics": dict(self.totals),
                  "coverage_by_class": self.coverage, **self.text_metadata}
        if self.args.mode == "rerank":
            result["arms"] = {key: self.row(key) for key in self.confusions}
            return result
        valid = self.totals["valid_pixels"]
        curves = {}
        for rule in RECOVERY_RULES:
            rows = []
            for key in self.confusions:
                if key[0] != rule:
                    continue
                row = {"threshold": key[1], **self.row(key)}
                row["new_wrong_pixels_per_1000_valid"] = 1000 * row["new_wrong_pixels"] / valid if valid else None
                rows.append(row)
            curves[rule] = rows
        result["curves"] = curves
        result["matched_budget_descriptive"] = [
            {"budget_new_wrong_pixels_per_1000_valid": budget,
             "arms": {rule: max(
                 (row for row in rows if row["new_wrong_pixels_per_1000_valid"] is not None
                  and row["new_wrong_pixels_per_1000_valid"] <= budget),
                 key=lambda row: (row["recovered_objects"], -row["lost_objects"], -row["new_wrong_pixels"]),
                 default=None,
             ) for rule, rows in curves.items()}}
            for budget in self.args.fp_budgets
        ]
        return result


def evaluate_views(args, model, text, data, device, seen):
    confusions = {mode: Confusion(data.classes, seen) for mode in VIEW_MODES}
    times = Counter()
    calls = {mode: Counter() for mode in VIEW_MODES}
    peaks = Counter()
    cuda = device.type == "cuda"
    for index, (image, target, _) in enumerate(data):
        image = image[None].to(device)
        target = target.numpy()
        valid = target != data.ignore_id
        for mode in VIEW_MODES:
            if index == 0:
                for _ in range(args.warmup):
                    predict_views(model, image, text, mode, args.window, args.stride)
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            logits, passes = predict_views(model, image, text, mode, args.window, args.stride)
            prediction = logits.argmax(1)[0]
            if cuda:
                torch.cuda.synchronize(device)
                peaks[mode] = max(peaks[mode], torch.cuda.max_memory_allocated(device))
            times[mode] += perf_counter() - start
            calls[mode].update(passes)
            confusions[mode].add(target[valid], prediction.cpu().numpy()[valid])
            del logits, prediction
        progress(index, len(data))

    arms = {mode: {**metric.report(), "mean_ms_per_image": 1000 * times[mode] / len(data),
                   "peak_cuda_allocated_mib": peaks[mode] / (2 ** 20) if cuda else None,
                   "encoder_views_total": dict(calls[mode]),
                   "encoder_views_per_image": {key: count / len(data) for key, count in calls[mode].items()}}
            for mode, metric in confusions.items()}
    checks = {}
    for mode, ref in (("whole", args.reference_whole), ("sliding", args.reference_sliding)):
        if ref is not None:
            observed = arms[mode]["miou_percent"]
            delta = observed - ref if observed is not None else None
            checks[mode] = {"reference_percent": ref, "difference_pp": delta,
                            "pass": delta is not None and abs(delta) <= args.reference_tolerance}
    return {"arms": arms, "endpoint_checks": checks, "endpoints_verified": bool(checks) and all(
        item["pass"] for item in checks.values())}


def progress(index, total):
    if (index + 1) % 100 == 0 or index + 1 == total:
        print(f"Evaluated {index + 1}/{total}", flush=True)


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
    if not len(data) or len(set(data.classes)) != len(data.classes):
        raise ValueError("Empty validation split or duplicate class names")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = state["metadata"]
    if metadata.get("schema") != 2 or metadata["config"]["variant"] != "B0" or metadata["prompt"] != PROMPT:
        raise ValueError("Use a schema-2 B0 checkpoint with its recorded standard prompt")
    seen = metadata["train_classes"]
    if args.mode != "views" and not (set(seen) < set(data.classes) and args.topk < len(data.classes)):
        raise ValueError("Semantic experiments require a held checkpoint and its complete evaluation vocabulary")
    if args.mode != "views" and set(data.classes) == set(CLASSES):
        if data.classes != CLASSES or data.ignore_id != 255:
            raise ValueError("iSAID expects the audited class order and ignore label 255")
        if set(data.classes) - set(seen) not in [set(held) for held in HELD_CLASSES.values()]:
            raise ValueError("Expected the recorded H1 or H2 training vocabulary for iSAID")
    model = CSeriesSegmenter(args.clip_weights, args.dino_weights, metadata["size"],
                             Config(**metadata["config"]), seen).to(device).eval()
    if metadata["weights"] != model.weight_hashes:
        raise ValueError("Frozen encoder hashes differ from the training metadata")
    model.core.load_state_dict(state["core"], strict=True)
    checkpoint = {"epoch": state.get("epoch"), "steps": state.get("steps"),
                  "seed": metadata.get("seed"), "train_manifest_sha256": metadata["manifest"],
                  "sha256": file_sha256(args.checkpoint)}
    del state
    text = model.text_features(data.classes)
    if args.mode == "views":
        report = evaluate_views(args, model, text, data, device, seen)
    else:
        experiment = SemanticExperiment(args, model, text, data.classes, seen, data.ignore_id)
        for index, (image, target, _) in enumerate(data):
            experiment.observe(model, image[None].to(device), text, target.numpy())
            progress(index, len(data))
        report = experiment.report()

    report.update(mode=args.mode, images=len(data), size=metadata["size"], weights=metadata["weights"],
                  checkpoint=checkpoint, train_classes=seen, eval_classes=data.classes,
                  held_classes=[c for c in data.classes if c not in seen] if args.mode != "views" else None,
                  ignore_id=data.ignore_id, manifest_sha256=file_sha256(args.manifest),
                  sample_ids_sha256=sample_ids_sha256(row["sample_id"] for row in data.rows),
                  prompt=PROMPT, torch_version=torch.__version__,
                  parameters={key: value for key, value in vars(args).items() if not isinstance(value, Path)})
    args.output.mkdir(parents=True, exist_ok=True)
    temp = args.output / "report.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output / "report.json")
    print(f"Saved {args.output / 'report.json'}", flush=True)
    return 1 if report.get("endpoint_checks") and not report["endpoints_verified"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
