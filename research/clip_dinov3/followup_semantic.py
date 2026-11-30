"""Frozen region evidence for B0 competition and candidate recovery."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


RERANK_ARMS = ("point_fixed", "region_fixed", "point_detailed", "region_detailed",
               "point_competitive", "region_competitive")
RECOVERY_RULES = ("raw", "inside_outside", "inside_outside_competitor")
PROPOSAL_SOURCES = ("clearclip", "native_clip")


@torch.inference_mode()
def clip_with_clear_readout(model, rgb):
    """Reuse OpenAI CLIP's penultimate features for a ClearCLIP-style last block."""
    visual = model.clip.visual
    block = visual.transformer.resblocks[-1]
    cache = []
    handle = block.register_forward_pre_hook(lambda _block, args: cache.append(args[0]))
    try:
        native = model.clip_tokens(rgb)[:, 1:].float()
    finally:
        handle.remove()
    if len(cache) != 1:
        raise RuntimeError("Expected one CLIP last-block invocation")
    x = block.ln_1(cache[0])
    attn = block.attn
    length, batch, width = x.shape
    heads = attn.num_heads
    head_width = width // heads
    query, _, value = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
    query = query.reshape(length, batch * heads, head_width).transpose(0, 1)
    value = value.reshape(length, batch * heads, head_width).transpose(0, 1)
    weights = ((query @ query.transpose(-1, -2)) * head_width ** -.5).softmax(dim=-1)
    output = (weights @ value).transpose(0, 1).reshape(length, batch, width)
    output = attn.out_proj(output).transpose(0, 1)
    clear = visual.ln_post(output) @ visual.proj
    return native, F.normalize(clear[:, 1:].float(), dim=-1)


def expand_grid(array, shape):
    """Expand a discrete grid using native-pixel centers and nearest patch membership."""
    gh, gw = array.shape[:2]
    h, w = shape
    y = patch_indices(gh, h)
    x = patch_indices(gw, w)
    return array[y[:, None], x[None, :]]


def patch_indices(grid_length, pixels):
    return ((2 * np.arange(pixels) + 1) * grid_length) // (2 * pixels)


def region_support(dino, center, radius, min_similarity):
    """An eight-connected region around a seed, on a clipped local DINO window."""
    y, x = center
    h, w = dino.shape[:2]
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    support = dino[y0:y1, x0:x1] @ dino[y, x] >= min_similarity
    support[y - y0, x - x0] = True
    components, _ = ndimage.label(support, structure=np.ones((3, 3), dtype=bool))
    mask = np.zeros((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = components == components[y - y0, x - x0]
    return mask


@dataclass(frozen=True)
class Competition:
    center: tuple
    support: np.ndarray
    candidates: tuple


def build_competitions(scores, dino, topk, margin, radius, affinity, max_regions):
    ranking = np.argsort(-scores, axis=-1, kind="stable")[..., :topk]
    first_two = np.take_along_axis(scores, ranking[..., :2], axis=-1)
    margins = first_two[..., 0] - first_two[..., 1]
    ambiguous = margins <= margin
    owners = np.full(scores.shape[:2], -1, dtype=np.int32)
    groups = []
    for flat_idx in np.argsort(margins.ravel(), kind="stable"):
        center = np.unravel_index(flat_idx, margins.shape)
        if margins[center] > margin or len(groups) == max_regions:
            break
        if owners[center] >= 0:
            continue
        support = region_support(dino, center, radius, affinity)
        candidates = tuple(int(c) for c in ranking[center])
        write = support & ambiguous & (owners < 0) & (ranking[..., 0] == candidates[0])
        owners[write] = len(groups)
        groups.append(Competition(center, support, candidates))
    return owners, groups


def competition_write_owners(baseline, owners, groups):
    """Keep only native pixels that still have the anchor's B0 winner."""
    pixel_owners = expand_grid(owners, baseline.shape)
    occupied = pixel_owners >= 0
    leaders = np.array([g.candidates[0] for g in groups], dtype=np.int64)
    pixel_owners[occupied] = np.where(
        baseline[occupied] == leaders[pixel_owners[occupied]], pixel_owners[occupied], -1,
    )
    return pixel_owners


def rerank_predictions(pixel_scores, baseline, clear, pixel_owners, groups, text_bank, weight):
    ordinary, detailed, competitive = text_bank
    predictions = {name: baseline.copy() for name in RERANK_ARMS}
    for index, group in enumerate(groups):
        select = pixel_owners == index
        if not select.any():
            continue
        leader, *challengers = group.candidates
        original = pixel_scores[select][:, challengers] - pixel_scores[select][:, [leader]]
        point = clear[group.center]
        area = clear[group.support].mean(axis=0)
        fixed_delta = ordinary[challengers] - ordinary[leader]
        detailed_delta = detailed[challengers] - detailed[leader]
        pair_delta = np.stack([competitive.get((c, leader), detailed[c])
                               - competitive.get((leader, c), detailed[leader]) for c in challengers])
        for suffix, difference in (("fixed", fixed_delta), ("detailed", detailed_delta), ("competitive", pair_delta)):
            for prefix, vector in (("point", point), ("region", area)):
                with np.errstate(over="raise", invalid="raise"):
                    margins = original + weight * (difference @ vector)
                best = margins.argmax(-1)
                change = margins[np.arange(len(best)), best] > 0
                predictions[f"{prefix}_{suffix}"][select] = np.where(change, np.array(challengers)[best], leader)
    return predictions


@dataclass(frozen=True)
class RecoveryCandidate:
    category: int
    support: np.ndarray
    original: float
    concentration: float
    competition: float
    has_outer_ring: bool

    @property
    def scores(self):
        return (self.original, self.original + self.concentration,
                self.original + self.concentration + self.competition)


def build_recovery_candidates(proposal_scores, verification_scores, baseline, dino, topk, radius, affinity, peaks, floor):
    """Vary nomination independently of the shared evidence used for acceptance."""
    ranking = np.argsort(-baseline, axis=-1, kind="stable")[..., :topk]
    result = []
    for category in range(proposal_scores.shape[-1]):
        nomination = proposal_scores[..., category]
        absent = ~(ranking == category).any(axis=-1)
        available = absent & (nomination >= floor)
        for _ in range(peaks):
            if not available.any():
                break
            center = np.unravel_index(np.where(available, nomination, -np.inf).argmax(), nomination.shape)
            region = region_support(dino, center, radius, affinity)
            available[region] = False
            write = absent & region
            evidence = verification_scores[..., category]
            interior = verification_scores[region].mean(axis=0)
            outer = ndimage.binary_dilation(region, structure=np.ones((3, 3), dtype=bool)) & ~region
            boundary_contrast = float(interior[category] - evidence[outer].mean()) if outer.any() else 0.
            rival_score = np.max(np.delete(interior, category))
            result.append(RecoveryCandidate(category, write, float(evidence[center]), boundary_contrast,
                                            float(interior[category] - rival_score), bool(outer.any())))
    return result


@dataclass(frozen=True)
class RecoveryWrite:
    candidate: RecoveryCandidate
    bounds: tuple
    mask: np.ndarray


def prepare_recovery_writes(candidates, native_topk):
    """Cache eligible native-coordinate masks, shared by every acceptance rule."""
    if not candidates:
        return []
    gh, gw = candidates[0].support.shape
    height, width = native_topk.shape[:2]
    y_map = patch_indices(gh, height)
    x_map = patch_indices(gw, width)
    writes = []
    for candidate in candidates:
        rows, cols = np.nonzero(candidate.support)
        row0, row1 = np.searchsorted(y_map, [rows.min(), rows.max() + 1])
        col0, col1 = np.searchsorted(x_map, [cols.min(), cols.max() + 1])
        bounds = (slice(row0, row1), slice(col0, col1))
        mask = candidate.support[y_map[row0:row1, None], x_map[None, col0:col1]]
        mask &= ~(native_topk[bounds] == candidate.category).any(axis=-1)
        if mask.any():
            writes.append(RecoveryWrite(candidate, bounds, mask))
    return writes


def recover_prediction(baseline, writes, rule, threshold):
    """Select from identical proposals; higher-scoring proposals own overlaps."""
    rank = RECOVERY_RULES.index(rule)
    result = baseline.copy()
    owners = np.full(baseline.shape, -1, dtype=np.int32)
    if threshold is None:
        return result, owners
    accepted = 0
    for proposed in sorted(writes, key=lambda w: w.candidate.scores[rank], reverse=True):
        if proposed.candidate.scores[rank] < threshold:
            break
        ownership = owners[proposed.bounds]
        write = proposed.mask & (ownership < 0)
        if write.any():
            result[proposed.bounds][write] = proposed.candidate.category
            ownership[write] = accepted
            accepted += 1
    return result, owners
