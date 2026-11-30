"""Matched semantic inference controls and their per-image diagnostics."""
from collections import Counter
from dataclasses import dataclass
import json

import numpy as np
from torch.nn import functional as F

from followup_metrics import Confusion, LabeledImage, per_class
from followup_semantic import (
    PROPOSAL_SOURCES, RECOVERY_RULES, RERANK_ARMS, build_competitions, build_recovery_candidates,
    clip_with_clear_readout, competition_write_owners, prepare_recovery_writes, recover_prediction,
    rerank_predictions,
)
from followup_views import b0_scores
from isaid_protocol import file_sha256


def get_text_bank(model, classes, path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    templates = tuple(spec["templates"])
    if not templates or len(set(templates)) != len(templates) or any(t.count("{}") != 1 for t in templates):
        raise ValueError("Descriptions require distinct templates with one {} placeholder each")
    banks = []
    for key in ("ordinary", "detailed"):
        descriptions = spec[key]
        if any(not isinstance(descriptions.get(c), str) or not descriptions[c].strip() for c in classes):
            raise ValueError(f"Descriptions require a {key} entry for every validation class")
        banks.append(model.text_features([descriptions[c] for c in classes], templates).cpu().numpy())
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
    require_finite("description embeddings", *banks, embeddings)
    return (*banks, dict(zip(directional, embeddings))), {
        "descriptions_sha256": file_sha256(path), "templates": templates,
        "directed_pairs": [[classes[a], classes[b]] for a, b in directional],
    }


def require_finite(context, *values):
    if any(not np.isfinite(value).all() for value in values):
        raise ValueError(f"Nonfinite scores or features in {context}")


@dataclass(frozen=True)
class SemanticFeatures:
    coarse: np.ndarray
    dense: np.ndarray
    clear: np.ndarray
    dino: np.ndarray
    logit_scale: float
    native_scores: np.ndarray | None


def extract_semantics(model, image, text, sample_id, include_native=False):
    rgb = model.resize_rgb(image)
    clip, clear = clip_with_clear_readout(model, rgb)
    dino = model.dino_tokens(rgb)
    side = model.size // 16
    coarse = b0_scores(model, clip, dino, text, (side, side))
    dense = F.interpolate(coarse, image.shape[-2:], mode="bilinear", align_corners=False)
    scale = model.clip.logit_scale.exp().float()
    native = None
    if include_native:
        native = (F.normalize(clip[0], dim=-1) @ text.T).reshape(side, side, -1).cpu().numpy()
    features = SemanticFeatures(
        coarse[0].permute(1, 2, 0).div(scale).cpu().numpy(),
        dense[0].permute(1, 2, 0).cpu().numpy(),
        clear[0].reshape(side, side, -1).cpu().numpy(),
        F.normalize(dino[0], dim=-1).reshape(side, side, -1).cpu().numpy(),
        float(scale), native,
    )
    require_finite(sample_id, features.coarse, features.dense, features.clear, features.dino, features.logit_scale)
    if native is not None:
        require_finite(f"{sample_id} native CLIP", native)
    return features


class SemanticExperiment:
    def __init__(self, args, model, text, classes, seen, ignore, locked=None):
        self.args, self.classes, self.ignore = args, classes, ignore
        self.held = [name for name in classes if name not in seen]
        self.baseline = Confusion(classes, seen)
        self.text_metadata = {}
        self.totals = Counter()
        self.locked = locked is not None
        scopes = ("rerank",) if args.mode == "rerank" else PROPOSAL_SOURCES
        self.coverage = {scope: per_class(classes) for scope in scopes}
        self.error_coverage = {scope: per_class(classes) for scope in scopes}
        if args.mode == "rerank":
            self.text_bank, self.text_metadata = get_text_bank(model, classes, args.descriptions)
            keys = RERANK_ARMS
            self.pair_changes = {key: Counter() for key in keys}
        else:
            self.text = text.cpu().numpy()
            if locked is None:
                keys = [(source, rule, threshold) for source in PROPOSAL_SOURCES for rule in RECOVERY_RULES
                        for threshold in [None, *sorted(args.thresholds)]]
            else:
                keys = [(source, rule, threshold) for source, rules in locked.items()
                        for rule, threshold in rules.items()]
            self.proposal_counts = {source: Counter() for source in PROPOSAL_SOURCES}
        self.confusions = {key: Confusion(classes, seen) for key in keys}
        self.change_counts = {key: Counter() for key in keys}
        self.object_counts = {key: per_class(classes) for key in keys}

    def observe(self, model, image, text, target, sample_id):
        features = extract_semantics(model, image, text, sample_id, include_native=self.args.mode == "recover")
        base = features.dense.argmax(-1)
        labeled = LabeledImage(target, self.ignore, base)
        self.totals.update(valid_pixels=int(labeled.valid.sum()), objects=len(labeled.sizes))
        self.baseline.add(labeled.truth, base[labeled.valid])
        if self.args.mode == "rerank":
            self.observe_rerank(features, labeled)
        else:
            self.observe_recovery(features, labeled, sample_id)

    def observe_rerank(self, features, labeled):
        args = self.args
        owners, groups = build_competitions(features.coarse, features.dino, args.topk, args.margin,
                                            args.radius, args.affinity, args.max_regions)
        pixel_owners = competition_write_owners(labeled.baseline, owners, groups)
        spatial = pixel_owners >= 0
        covered = spatial & labeled.valid
        legal = np.zeros_like(spatial)
        exact_pair = np.zeros_like(spatial)
        has_pair = np.zeros_like(spatial)
        if groups:
            allow = np.zeros((len(groups), len(self.classes)), dtype=bool)
            paired = np.zeros_like(allow)
            for index, group in enumerate(groups):
                allow[index, list(group.candidates)] = True
                leader, *rivals = group.candidates
                for rival in rivals:
                    paired[index, rival] = (rival, leader) in self.text_bank[2]
            group_indices = pixel_owners[covered]
            legal[covered] = allow[group_indices, labeled.target[covered]]
            exact_pair[covered] = paired[group_indices, labeled.target[covered]]
            has_pair[covered] = paired.any(axis=1)[group_indices]
        self.totals.update(proposed_regions=len(groups), pixels_with_paired_comparison=int(has_pair.sum()))
        self.record_coverage("rerank", labeled, spatial, legal, exact_pair)
        predictions = rerank_predictions(
            features.dense, labeled.baseline, features.clear, pixel_owners, groups, self.text_bank,
            args.weight * features.logit_scale,
        )
        for key, prediction in predictions.items():
            self.record(key, prediction, labeled)
            correct = prediction == labeled.target
            self.pair_changes[key].update(
                corrected_pixels=int((has_pair & correct & (labeled.baseline != labeled.target)).sum()),
                overwritten_correct_pixels=int((has_pair & ~correct & (labeled.baseline == labeled.target)).sum()),
                exact_pair_corrected_pixels=int((exact_pair & correct).sum()),
            )

    def observe_recovery(self, features, labeled, sample_id):
        args = self.args
        clear_scores = features.clear @ self.text.T
        require_finite(f"{sample_id} ClearCLIP similarity", clear_scores)
        native_topk = np.argsort(-features.dense, axis=-1, kind="stable")[..., :args.topk].copy()
        nominations = {"clearclip": clear_scores, "native_clip": features.native_scores}
        for source, scores in nominations.items():
            proposals = build_recovery_candidates(
                scores, clear_scores, features.coarse, features.dino,
                args.topk, args.radius, args.affinity, args.peaks, args.proposal_floor,
            )
            writes = prepare_recovery_writes(proposals, native_topk)
            spatial = np.zeros_like(labeled.valid)
            legal = np.zeros_like(labeled.valid)
            for write in writes:
                spatial[write.bounds] |= write.mask
                legal[write.bounds] |= write.mask & (labeled.target[write.bounds] == write.candidate.category)
            self.proposal_counts[source].update(
                proposed_regions=len(proposals), eligible_regions=len(writes),
                proposals_without_outer_ring=sum(not c.has_outer_ring for c in proposals),
            )
            self.record_coverage(source, labeled, spatial, legal)
            for key in self.confusions:
                proposal_source, rule, threshold = key
                if proposal_source == source:
                    prediction, ownership = recover_prediction(labeled.baseline, writes, rule, threshold)
                    self.record(key, prediction, labeled, ownership)

    def record_coverage(self, scope, labeled, spatial, legal, paired=None):
        labeled.coverage(spatial, legal, self.classes, self.coverage[scope])
        labeled.baseline_error_coverage(spatial, legal, self.classes, self.error_coverage[scope], paired)

    def record(self, key, prediction, labeled, owners=None):
        self.confusions[key].add(labeled.truth, prediction[labeled.valid])
        labeled.changes(prediction, self.change_counts[key], self.object_counts[key], self.classes, owners)

    def row(self, key):
        objects = self.object_counts[key]
        return {
            **self.confusions[key].report(), **self.change_counts[key],
            "object_changes_by_class": objects,
            "held_recovered_objects": sum(objects[name]["recovered"] for name in self.held),
            "held_lost_objects": sum(objects[name]["lost"] for name in self.held),
        }

    def recovery_curves(self):
        valid = self.totals["valid_pixels"]
        curves = {source: {rule: [] for rule in RECOVERY_RULES} for source in PROPOSAL_SOURCES}
        for key in self.confusions:
            source, rule, threshold = key
            row = {"threshold": threshold, **self.row(key)}
            row["new_wrong_pixels_per_1000_valid"] = 1000 * row["new_wrong_pixels"] / valid if valid else None
            curves[source][rule].append(row)
        return curves

    def report(self):
        result = {"baseline": self.baseline.report(), "diagnostics": dict(self.totals), **self.text_metadata}
        if self.args.mode == "rerank":
            result["coverage_by_class"] = self.coverage["rerank"]
            result["baseline_errors_by_class"] = self.error_coverage["rerank"]
            result["arms"] = {key: {**self.row(key), "paired_regions": self.pair_changes[key]}
                              for key in self.confusions}
        else:
            result["proposal_diagnostics"] = self.proposal_counts
            result["coverage_by_source_and_class"] = self.coverage
            result["baseline_errors_by_source_and_class"] = self.error_coverage
            curves = self.recovery_curves()
            if self.locked:
                result["locked_arms"] = {source: {rule: rows[0] for rule, rows in rules.items()}
                                         for source, rules in curves.items()}
            else:
                result["curves"] = curves
                result["matched_budget_descriptive"] = [
                    {"budget_new_wrong_pixels_per_1000_valid": budget, "arms": select_under_budget(curves, budget)}
                    for budget in self.args.fp_budgets
                ]
        return result


def select_under_budget(curves, budget):
    """Select held object recovery first and resolve ties conservatively."""
    return {
        source: {rule: max(
            (row for row in rows if row["new_wrong_pixels_per_1000_valid"] is not None
             and row["new_wrong_pixels_per_1000_valid"] <= budget),
            key=lambda row: (row["held_recovered_objects"], -row["held_lost_objects"],
                             -row["new_wrong_pixels"], -row["overwritten_correct_pixels"],
                             row["threshold"] is None),
            default=None,
        ) for rule, rows in rules.items()}
        for source, rules in curves.items()
    }
