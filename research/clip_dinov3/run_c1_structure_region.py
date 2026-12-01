"""Train a shared C1 score reassembler or compare frozen region geometries."""

import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from c1_reassembly import SharedScoreReassembly, bilinear
from c1_regions import (accumulate_geometry, dino_proposals, pixel_patches,
                        pool_patch_scores, region_predictions)
from followup_metrics import Confusion, LabeledImage, per_class
from isaid_protocol import file_sha256, sample_ids_sha256
from run_b0_followup import progress, publish_report


SCHEMA = "c1-shared-score-reassembly-v1"
FROZEN_CHECKPOINT_FIELDS = {
    "metadata", "core", "epoch", "steps", "seen", "cursor", "optimizer",
    "progress", "rng_cpu", "rng_cuda", "checkpoint_kind",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for mode in ("train-a", "eval-a", "eval-b"):
        sub = subparsers.add_parser(mode)
        for name in ("manifest", "checkpoint", "clip-weights", "dino-weights", "output"):
            sub.add_argument("--" + name, type=Path, required=True)
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--limit", type=int, help="Use the first N images for a smoke run")

    train = subparsers.choices["train-a"]
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--radius", type=float, default=1., help="Maximum per-axis displacement in patches")

    eval_a = subparsers.choices["eval-a"]
    for mode in ("eval-a", "eval-b"):
        subparsers.choices[mode].add_argument("--protocol", choices=("source", "transfer"), default="source",
                                             help="Transfer disables class-name-based seen and held scores")
    eval_a.add_argument("--head", type=Path, required=True)
    eval_a.add_argument("--rotations", type=int, choices=(1, 4), default=1)

    eval_b = subparsers.choices["eval-b"]
    eval_b.add_argument("--thresholds", type=float, nargs="+", default=(.65, .80, .90))
    eval_b.add_argument("--proposals", type=int, default=64)
    eval_b.add_argument("--per-word-regions", type=int, default=3)
    eval_b.add_argument("--min-score", type=float, default=-1.,
                        help="Minimum CLIP cosine for both decisions. Default disables rejection by score.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.mode == "train-a" and not (
        args.epochs >= 1 and args.batch_size >= 1 and args.workers >= 0
        and math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.radius) and args.radius > 0
    ):
        parser.error("Invalid training configuration")
    if args.mode == "eval-b" and not (
        args.proposals >= 1 and 1 <= args.per_word_regions <= args.proposals and -1 <= args.min_score <= 1
        and all(-1 <= value <= 1 for value in args.thresholds)
        and len(set(args.thresholds)) == len(args.thresholds)
    ):
        parser.error("Invalid region configuration")
    return args


def load_c1(args, device):
    # Initializes the pinned CLIP/DINO imports used by the original entry point.
    from run import PROMPT
    from combination_core import Config
    from combination_model import CSeriesSegmenter

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    if (meta.get("schema") != 2 or meta["config"]["variant"] != "C1" or meta["prompt"] != PROMPT
            or set(state) - FROZEN_CHECKPOINT_FIELDS or meta.get("clip_update", "frozen") != "frozen"):
        raise ValueError("Expected an archived schema-2 C1 checkpoint with frozen CLIP and DINO")
    config = Config(**meta["config"])
    model = CSeriesSegmenter(args.clip_weights, args.dino_weights, meta["size"], config, meta["train_classes"])
    if model.weight_hashes != meta["weights"]:
        raise ValueError("Encoder weights do not match the checkpoint")
    model.core.load_state_dict(state["core"], strict=True)
    model.requires_grad_(False).eval().to(device)
    checkpoint = {key: state.get(key) for key in ("epoch", "steps")}
    checkpoint.update(sha256=file_sha256(args.checkpoint), source_manifest_sha256=meta["manifest"],
                      seed=meta.get("seed"), size=meta["size"], weights=meta["weights"],
                      train_classes=meta["train_classes"], prompt=meta["prompt"], decoder=config.decoder,
                      source_data_sha256=meta.get("data_sha256"))
    return model, checkpoint


@torch.no_grad()
def c1_scores(model, image, text, stage):
    from combination_core import map_grid

    clip, dino, clip_layers, dino_layers, guides, grid = model.extract(image)
    output = model.core(clip, dino, text, model.clip.logit_scale.exp().float(), grid, image.shape[-2:],
                        clip_layers, dino_layers, guides, score_stage=stage)
    return output, map_grid(dino, grid)


def train_reassembly(args, model, data, text, device, identity):
    from model import DINO_WIDTH
    from run_combinations import atomic_save, data_order, loader

    head = SharedScoreReassembly(DINO_WIDTH, radius=args.radius).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    epochs = []
    for epoch in range(args.epochs):
        stats = Counter(updates=0, skipped_batches=0, loss=0.)
        for image, target, _ in loader(data, args, data_order(data, args.seed, epoch)):
            if not (target != data.ignore_id).any():
                stats["skipped_batches"] += 1
                continue
            target = target.to(device)
            output, guide = c1_scores(model, image.to(device), text, "coarse")
            logits = head(output["coarse_logits"], guide, target.shape[-2:])
            loss = F.cross_entropy(logits, target, ignore_index=data.ignore_id)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite reconstruction loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            stats["updates"] += 1
            stats["loss"] += loss.item()
        if not stats["updates"]:
            raise ValueError("No supervised reconstruction updates")
        epochs.append({"updates": stats["updates"], "skipped_batches": stats["skipped_batches"],
                       "mean_loss": stats["loss"] / stats["updates"]})
        print(f"Completed reconstruction epoch {epoch + 1}/{args.epochs}", flush=True)

    if any(not torch.isfinite(parameter).all() for parameter in head.parameters()):
        raise FloatingPointError("Nonfinite reconstruction weights")
    destination = args.output / "head.pt"
    atomic_save(destination, {"schema": SCHEMA, "checkpoint_sha256": identity["checkpoint"]["sha256"],
                              "radius": args.radius, "train_limit": args.limit, "head": head.state_dict()})
    return {"epochs": epochs, "head_sha256": file_sha256(destination),
            "settings": {key: getattr(args, key) for key in ("epochs", "batch_size", "seed", "lr", "radius")}}


def evaluate_reassembly(args, model, data, text, device, identity):
    from model import DINO_WIDTH

    state = torch.load(args.head, map_location="cpu", weights_only=True)
    if state["schema"] != SCHEMA or state["checkpoint_sha256"] != identity["checkpoint"]["sha256"]:
        raise ValueError("The reconstruction head must match the exact C1 checkpoint")
    head = SharedScoreReassembly(DINO_WIDTH, radius=state["radius"]).to(device).eval()
    head.load_state_dict(state["head"], strict=True)
    names = ("bilinear", "native_decoder", "shared_reassembly")
    metrics = PairedMetrics(data, identity, names)
    for index in range(len(data)):
        image, truth, _ = data[index]
        image = image[None].to(device)
        totals = {}
        for rotation in range(args.rotations):
            rotated = torch.rot90(image, rotation, (-2, -1))
            output, guide = c1_scores(model, rotated, text, "both")
            size = rotated.shape[-2:]
            coarse = output["coarse_logits"]
            views = (bilinear(coarse, size), output["logits"], head(coarse, guide, size))
            for name, logits in zip(names, views):
                logits = torch.rot90(logits, -rotation, (-2, -1))
                if name in totals:
                    totals[name].add_(logits)
                else:
                    totals[name] = logits
        metrics.add(truth.numpy(), {name: predictions(logits) for name, logits in totals.items()}, "bilinear")
        progress(index, len(data))
    return {**metrics.report(), "rotations": args.rotations, "head_sha256": file_sha256(args.head),
            "radius": head.radius, "head_train_limit": state["train_limit"]}


def predictions(logits):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite logits in evaluation")
    return logits.argmax(1)[0].cpu().numpy()


def valid_boundary(target, valid):
    boundary = np.zeros_like(valid)
    for axis in (0, 1):
        lo = tuple(slice(None, -1) if i == axis else slice(None) for i in (0, 1))
        hi = tuple(slice(1, None) if i == axis else slice(None) for i in (0, 1))
        transition = valid[lo] & valid[hi] & (target[lo] != target[hi])
        boundary[lo] |= transition
        boundary[hi] |= transition
    return boundary


class PairedMetrics:
    def __init__(self, data, identity, names):
        self.classes = data.classes
        self.ignore = data.ignore_id
        seen = None if identity["protocol"] == "transfer" else identity["checkpoint"]["train_classes"]
        self.metrics = {name: Confusion(self.classes, seen, allow_abstentions=True) for name in names}
        self.changes = {name: Counter() for name in names}
        self.class_changes = {name: per_class(self.classes) for name in names}
        self.valid_pixels = 0

    def add(self, target, arms, reference, labeled=None):
        baseline = arms[reference]
        if labeled is None:
            labeled = LabeledImage(target, self.ignore, baseline)
        self.valid_pixels += int(labeled.valid.sum())
        boundary = valid_boundary(target, labeled.valid)
        base_correct = baseline == target
        for name, prediction in arms.items():
            self.metrics[name].add(labeled.truth, prediction[labeled.valid])
            if name == reference:
                continue
            changes = self.changes[name]
            labeled.changes(prediction, changes, self.class_changes[name], self.classes)
            correct = prediction == target
            gains = labeled.valid & ~base_correct & correct
            losses = labeled.valid & base_correct & ~correct
            changes.update(boundary_corrected_pixels=int((boundary & gains).sum()),
                           boundary_overwritten_correct_pixels=int((boundary & losses).sum()),
                           interior_corrected_pixels=int((~boundary & gains).sum()),
                           interior_overwritten_correct_pixels=int((~boundary & losses).sum()))

    def report(self):
        if not self.valid_pixels:
            raise ValueError("No valid pixels in evaluation")
        return {"valid_pixels": self.valid_pixels, "arms": {
            name: {**metric.report(), "paired_changes": self.changes[name],
                   "paired_changes_by_class": self.class_changes[name]}
            for name, metric in self.metrics.items()
        }}


def evaluate_regions(args, model, data, text, device, identity):
    algorithms = ("region_to_word", "word_to_region")
    suffixes = ("_pure", "_overlay", "_clip_overlay", "_patch_clip_overlay")
    names = ("dense_c1", "dense_clip", *(name + suffix for name in algorithms for suffix in suffixes))
    metrics = PairedMetrics(data, identity, names)
    geometry = per_class(data.classes)
    counts = Counter()
    for index in range(len(data)):
        image, truth, _ = data[index]
        output, guide = c1_scores(model, image[None].to(device), text, "both")
        dense = predictions(output["logits"])
        target = truth.numpy()
        dense_clip = predictions(bilinear(output["native_scores"], image.shape[-2:]))
        features = guide[0].permute(1, 2, 0).cpu().numpy()
        scores = output["native_scores"][0].flatten(1).T.cpu().numpy().astype(np.float64)
        if not np.isfinite(features).all() or not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite features or CLIP scores in regional evaluation")
        patch_ids = pixel_patches(features.shape[:2], image.shape[-2:])
        patch_clip = scores.argmax(axis=1)[patch_ids]
        pixel_counts = np.bincount(patch_ids.ravel(), minlength=len(scores))
        masks = dino_proposals(features, args.thresholds, args.proposals)
        weights = masks * pixel_counts
        nonempty = weights.sum(axis=1) > 0
        masks = masks[nonempty]
        region_scores = pool_patch_scores(weights[nonempty], scores)
        decisions = region_predictions(masks, region_scores, args.min_score, args.per_word_regions)
        arms = {"dense_c1": dense, "dense_clip": dense_clip}
        counts["unique_proposals"] += len(masks)
        for name, (prediction, pairs) in decisions.items():
            native = prediction[patch_ids]
            covered = native >= 0
            arms[name + "_pure"] = native
            arms[name + "_overlay"] = np.where(covered, native, dense)
            arms[name + "_clip_overlay"] = np.where(covered, dense_clip, dense)
            arms[name + "_patch_clip_overlay"] = np.where(covered, patch_clip, dense)
            counts[name + "_pairs"] += len(pairs)
            counts[name + "_covered_valid_pixels"] += int((covered & (target != data.ignore_id)).sum())
        labeled = LabeledImage(target, data.ignore_id, dense)
        accumulate_geometry(labeled, masks, patch_ids, scores, decisions, data.classes, geometry)
        metrics.add(target, arms, "dense_c1", labeled=labeled)
        progress(index, len(data))
    totals = Counter()
    for counts_by_class in geometry.values():
        totals.update(counts_by_class)
    return {**metrics.report(), "rotations": 1, "counts": counts, "geometry_total": totals,
            "geometry_by_class": geometry, "settings": {
                "thresholds": args.thresholds, "max_proposals_per_image": args.proposals,
                "per_word_regions": args.per_word_regions, "min_score": args.min_score}}


def main():
    args = parse_args()
    from run import ManifestSplit

    training = args.mode == "train-a"
    torch.manual_seed(args.seed if training else 42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    data = ManifestSplit(args.manifest, "train" if training else "val", args.limit)
    ids = [row["sample_id"] for row in data.rows]
    if not ids or not data.classes or len(set(ids)) != len(ids) or len(set(data.classes)) != len(data.classes):
        raise ValueError("Empty split or vocabulary, duplicate samples or duplicate class names")
    model, checkpoint = load_c1(args, device)
    protocol = "source" if training else args.protocol
    manifest_hash = file_sha256(args.manifest)
    if protocol == "source" and manifest_hash != checkpoint["source_manifest_sha256"]:
        raise ValueError("Source runs require the original C1 manifest. For a different target, use --protocol transfer.")
    if training and tuple(data.classes) != model.train_classes:
        raise ValueError("Head training needs the checkpoint's ordered training vocabulary")
    if protocol == "source" and not set(model.train_classes).issubset(data.classes):
        raise ValueError("Source evaluation needs the complete training vocabulary in its evaluation vocabulary")
    identity = {"checkpoint": checkpoint, "manifest_sha256": manifest_hash,
                "sample_ids_sha256": sample_ids_sha256(ids), "classes": data.classes, "ignore_id": data.ignore_id,
                "images": len(ids), "limit": args.limit, "device": str(device), "protocol": protocol}
    text = model.text_features(data.classes)
    if not torch.isfinite(text).all():
        raise ValueError("Nonfinite text embeddings")
    if training:
        args.output.mkdir(parents=True, exist_ok=False)
        results = train_reassembly(args, model, data, text, device, identity)
    else:
        if (args.output / "report.json").exists():
            raise FileExistsError("Choose a fresh output directory for each evaluation")
        evaluate = evaluate_reassembly if args.mode == "eval-a" else evaluate_regions
        with torch.inference_mode():
            results = evaluate(args, model, data, text, device, identity)
    publish_report(args.output, {"mode": args.mode, **identity, **results}, threshold_lock=None)


if __name__ == "__main__":
    main()
