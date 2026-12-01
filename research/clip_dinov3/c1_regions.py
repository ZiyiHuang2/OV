"""Vocabulary-independent DINO proposals and frozen CLIP region naming."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from followup_semantic import patch_indices


def dino_proposals(features, thresholds, budget):
    """Collect unique four-connected regions from different DINO edge thresholds.

    Keep the largest components first at each threshold and allocate slots
    round-robin across thresholds. Equal-sized components use raster order.
    """
    height, width, channels = features.shape
    vectors = features.reshape(-1, channels)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    indices = np.arange(len(vectors)).reshape(height, width)
    starts = np.concatenate((indices[:, :-1].ravel(), indices[:-1, :].ravel()))
    ends = np.concatenate((indices[:, 1:].ravel(), indices[1:, :].ravel()))
    affinity = (vectors[starts] * vectors[ends]).sum(axis=1)
    partitions = []
    for threshold in thresholds:
        keep = affinity >= threshold
        graph = csr_matrix((np.ones(keep.sum()), (starts[keep], ends[keep])),
                           shape=(len(vectors), len(vectors)))
        count, labels = connected_components(graph, directed=False)
        order = np.argsort(-np.bincount(labels), kind="stable")
        partitions.append((labels, iter(order[:count])))
    masks = []
    unique = set()
    while partitions and len(masks) < budget:
        remaining = []
        for labels, order in partitions:
            for region in order:
                mask = labels == region
                signature = np.packbits(mask).tobytes()
                if signature in unique:
                    continue
                unique.add(signature)
                masks.append(mask)
                remaining.append((labels, order))
                break
            if len(masks) == budget:
                break
        partitions = remaining
    return np.asarray(masks, dtype=bool).reshape(-1, height * width)


def pixel_patches(grid, native_size):
    height, width = grid
    y, x = (patch_indices(n, pixels) for n, pixels in zip(grid, native_size))
    return y[:, None] * width + x


def component_weights(labeled, patch_ids, num_patches):
    """Count the native pixels of each semantic component in each patch."""
    valid = labeled.valid
    component_ids = labeled.object_ids[valid] - 1
    return csr_matrix((np.ones(len(component_ids), dtype=np.int64), (component_ids, patch_ids[valid])),
                      shape=(len(labeled.categories), num_patches))


def pool_patch_scores(weights, scores):
    total = np.asarray(weights.sum(axis=1)).reshape(-1, 1)
    return (weights @ scores) / np.maximum(total, 1)


def region_predictions(masks, scores, min_score, per_word_regions):
    """Compare one name per proposal with a bounded retrieval list per word."""
    ids = np.arange(len(masks))
    winners = scores.argmax(axis=1)
    primary = scores[ids, winners]
    region_first = [(int(r), int(winners[r])) for r in ids[primary >= min_score]]

    word_first = []
    for word, col in enumerate(scores.T):
        selected = np.argsort(-col, kind="stable")[:per_word_regions]
        word_first.extend((int(r), word) for r in selected if col[r] >= min_score)

    def rasterize(pairs):
        pred = np.full(masks.shape[1], -1, dtype=np.int64)
        confidence = np.full(masks.shape[1], -np.inf)
        for region, word in sorted(pairs):
            better = masks[region] & (scores[region, word] > confidence)
            confidence[better] = scores[region, word]
            pred[better] = word
        return pred, pairs

    return {"region_to_word": rasterize(region_first), "word_to_region": rasterize(word_first)}


def accumulate_geometry(labeled, masks, patch_ids, patch_scores, decisions, classes, counts):
    """Measure candidate recall and accepted names before pixel arbitration."""
    gt_weights = component_weights(labeled, patch_ids, len(patch_scores))
    oracle_name = pool_patch_scores(gt_weights, patch_scores).argmax(axis=1)
    intersection = gt_weights @ masks.T
    areas = np.asarray(gt_weights.sum(axis=0)).ravel() @ masks.T
    union = labeled.sizes[:, None] + areas - intersection
    iou = intersection / np.maximum(union, 1)
    best_iou = iou.max(axis=1, initial=0.)
    matched = iou >= .5
    for class_id, name in enumerate(classes):
        keep = labeled.categories == class_id
        counts[name].update(
            components=int(keep.sum()),
            best_iou_sum=float(best_iou[keep].sum()),
            match_iou25=int((best_iou[keep] >= .25).sum()),
            match_iou50=int((best_iou[keep] >= .50).sum()),
            oracle_correct_name=int((oracle_name[keep] == class_id).sum()),
        )
        for method, (_, pairs) in decisions.items():
            regions = [region for region, word in pairs if word == class_id]
            named = matched[keep][:, regions].any(axis=1)
            counts[name][method + "_accepted_correct_name_iou50"] += int(named.sum())
