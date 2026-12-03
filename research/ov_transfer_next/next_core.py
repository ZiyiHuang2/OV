"""M-series v2 heads. Historical ov_transfer stays unchanged."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ov_transfer"))
from configs import resolve
from core import (
    TransferHead, LayerAdapter, Interaction, EvidenceGate, SpatialCost,
    GuidedDecoder, LinearClassMix, cosine, unit, shared_text, map_grid,
    zero_linear, zero_conv,
)
from combination_core import DecodeStage

ARMS = ("A04-P10", "M01-P10", "M02", "M03", "M04", "M05", "M06")


class StageUpdate(nn.Module):
    """Both visual and text states are returned, rather than readout scores alone."""
    def __init__(self, dim, rank, native_guidance):
        super().__init__()
        self.native_guidance = native_guidance
        self.tq, self.vk, self.vv = [nn.Linear(dim, rank, bias=False) for _ in range(3)]
        self.vq, self.tk, self.tv = [nn.Linear(dim, rank, bias=False) for _ in range(3)]
        self.tout, self.vout = zero_linear(rank, dim), zero_linear(rank, dim)
        self.tnull = nn.Parameter(torch.randn(rank) / rank**.5)
        self.vnull = nn.Parameter(torch.randn(rank) / rank**.5)

    @staticmethod
    def read(q, k, v, null, bias=None):
        score = 6. * (unit(q) @ unit(k).transpose(-1, -2))
        if bias is not None:
            score = score + bias
        # The null has zero value and makes absence a permissible outcome.
        score = score - torch.log(score.new_tensor(k.shape[1], dtype=torch.float32))
        null_score = 6. * (unit(q) * unit(null)).sum(-1, keepdim=True)
        return torch.cat((score, null_score), -1).softmax(-1)[..., :-1] @ v

    def forward(self, visual, text, original_text, native):
        v, t = unit(visual), unit(text)
        # Bounded soft evidence, never a candidate filter. Same native logits
        # are retained for the independent A04 score anchor.
        bias = 2. * native.clamp(-1., 1.) if self.native_guidance else None
        delta_t = self.read(self.tq(t), self.vk(v), self.vv(v), self.tnull,
                            None if bias is None else bias.transpose(1, 2))
        t = unit(t + self.tout(delta_t) + .25 * original_text)
        delta_v = self.read(self.vq(v), self.tk(t), self.tv(t), self.vnull, bias)
        return unit(v + self.vout(delta_v)), t


class ProgressiveInteraction(nn.Module):
    """Every stage receives raw-layer evidence and the previous visual/text states."""
    def __init__(self, dim, count, rank, native_guidance):
        super().__init__()
        self.layer_maps = nn.ModuleList(nn.Sequential(nn.Linear(dim, rank, bias=False), zero_linear(rank, dim)) for _ in range(count))
        self.stages = nn.ModuleList(StageUpdate(dim, rank, native_guidance) for _ in range(count))

    def forward(self, base, layers, text, native):
        original = unit(shared_text(text, len(base)))
        v, t = unit(base), original
        states = []
        if len(layers) != len(self.stages):
            raise ValueError("Unexpected stage count")
        for lift, stage, raw_layer in zip(self.layer_maps, self.stages, layers):
            # Preserve a direct raw-layer route and carry the preceding state.
            v, t = stage(unit(v + lift(unit(raw_layer))), t, original, native)
            states.append(v)
        return v, t, tuple(states)


class HighDimPrediction(nn.Module):
    """Learned subspace correlations -> serial aggregation -> high-dimensional decoding."""
    def __init__(self, dim, layer_count, rank, groups=4, width=32, upsampler="guided"):
        super().__init__()
        sub = max(4, rank // groups)
        self.groups, self.sub = groups, sub
        projected = groups * sub
        self.vproj = nn.ModuleList(nn.Linear(dim, projected, bias=False)
                                  for _ in range(layer_count + 1))
        self.tproj = nn.ModuleList(nn.Linear(dim, projected, bias=False)
                                  for _ in range(layer_count + 1))
        self.embed = nn.Linear(2 + (layer_count + 1) * groups, width)
        self.spatial = SpatialCost(width, dim)
        self.classes = LinearClassMix(width, dim)
        # Reuse production-tested, image-guided high-dimensional upsampling stages.
        self.upsampler = upsampler
        self.stages = (nn.ModuleList([DecodeStage(width, 16, dim, 0, dim, 2),
                                      DecodeStage(16, 8, dim, 0, dim, 4)])
                       if upsampler == "guided" else None)
        self.out = zero_conv(8 if upsampler == "guided" else width, 1)
        self.coarse_out = zero_linear(width, 1)

    def forward(self, score, native, layers, visual, text, anchor_text, grid, output_size, *, upsampler=None, rgb=None):
        b, n, k = score.shape
        parts = [score.unsqueeze(-1), native.unsqueeze(-1)]
        for v, vp, tp in zip((*layers, visual), self.vproj, self.tproj):
            vg = unit(vp(unit(v)).reshape(b, n, self.groups, self.sub))
            tg = unit(tp(unit(shared_text(text, b))).reshape(b, k, self.groups, self.sub))
            parts.append(torch.einsum("bngd,bkgd->bnkg", vg, tg))
        x = self.spatial(self.embed(torch.cat(parts, -1)), visual, grid)
        maps = x.permute(0, 2, 3, 1).reshape(b*k, -1, *grid)
        maps = self.classes(maps, anchor_text, b)
        aggregated = maps.reshape(b, k, -1, n).permute(0, 3, 1, 2)
        coarse = score + self.coarse_out(aggregated).squeeze(-1)
        raw = torch.stack((map_grid(coarse, grid), map_grid(native, grid)), 2).reshape(b*k, 2, *grid)
        if self.upsampler == "guided":
            for stage, layer in zip(self.stages, (layers[-2], layers[-3])):
                maps = stage(maps, anchor_text, map_grid(layer, grid), raw, b)
            delta = self.out(maps).reshape(b, k, *maps.shape[-2:])
        else:
            if upsampler is None or rgb is None:
                raise ValueError("AnyUp backend requires verified model and RGB guidance")
            # Keep all evidence channels through the pretrained high-resolution
            # interpolator. Chunk classes; never detach the task-head features.
            maps = maps.reshape(b, k, -1, *grid)
            target = (4*grid[0], 4*grid[1])
            pieces = []
            for start in range(0, k, 4):
                chunk = maps[:, start:start+4]
                c = chunk.shape[1]
                guide = rgb[:, None].expand(-1,c,-1,-1,-1).reshape(b*c,*rgb.shape[1:])
                hi = upsampler(guide, chunk.reshape(b*c,-1,*grid),
                               output_size=target, q_chunk_size=64)
                if hi.shape != (b*c,maps.shape[2],*target):
                    raise ValueError("AnyUp feature shape mismatch")
                pieces.append(self.out(hi).reshape(b,c,*target))
            delta = torch.cat(pieces, 1)
        resize = lambda z: F.interpolate(z, output_size, mode="bilinear", align_corners=False)
        return coarse, resize(map_grid(coarse, grid)) + resize(delta)


class MultiPrototype(nn.Module):
    """Class-shared soft selection among actual distinct text embeddings."""
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.gate = EvidenceGate()

    def forward(self, visual, prototypes, valid, score, grid):
        if prototypes is None or valid is None:
            raise ValueError("M06 requires an explicit text prototype bank and mask")
        logits = torch.einsum("bnd,kpd->bnkp", unit(visual), unit(prototypes))
        weight = (self.log_temperature.exp().clamp(.1, 30.) * logits).masked_fill(
            ~valid[None, None], -torch.inf).softmax(-1)
        evidence = (weight * logits).sum(-1)
        return torch.lerp(score, evidence, self.gate(score, evidence, grid))


class NextHead(nn.Module):
    def __init__(self, arm, dim, rank=64, layer_count=4, upsampler="guided"):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        if upsampler not in ("guided", "anyup") or (upsampler == "anyup" and arm not in ("M04", "M05")):
            raise ValueError("AnyUp is supported by M04/M05")
        # Three historical compositions can reuse old head verbatim.
        legacy = {"A04-P10": resolve("A04"),
                  "M01-P10": resolve("M01", combination=("A04", "C-X01")),
                  "M03": resolve("B02", interaction_base="A04")}
        if arm in legacy:
            self.legacy = TransferHead(legacy[arm], dim, layer_count, rank)
            return
        self.legacy = None
        self.adapter = LayerAdapter(dim, layer_count, 2*rank)
        self.progressive = (ProgressiveInteraction(dim, layer_count, rank, arm == "M05")
                            if arm in ("M02", "M05") else None)
        self.interaction = Interaction(dim, rank, "both") if self.progressive is None else None
        self.anchor = EvidenceGate()
        self.high = HighDimPrediction(dim, layer_count, rank, upsampler=upsampler) if arm in ("M04", "M05") else None
        self.decoder = GuidedDecoder(dim, 0, dim) if self.high is None else None
        self.prototypes = MultiPrototype() if arm == "M06" else None

    def forward(self, raw, layers, text, grid, output_size, scale, *,
                native_raw=None, prototypes=None, prototype_mask=None, upsampler=None, rgb=None):
        native_raw = raw if native_raw is None else native_raw
        if self.legacy is not None:
            # Legacy frozen heads use their own raw reference. Fine-tuned
            # references need the new independent-native mechanism; fail closed.
            if native_raw is not raw:
                raise ValueError("Legacy composed arms only support frozen encoder")
            return self.legacy(raw, layers, text, grid, output_size, scale)
        native = cosine(native_raw, text)
        base, _ = self.adapter(raw, layers)
        if self.progressive is not None:
            visual, queries, _ = self.progressive(base, layers, text, native)
            match_layers = layers
            score = cosine(visual, queries)
        else:
            visual, match_layers = base, layers
            score, queries = self.interaction(base, text, grid)
        if self.prototypes is not None:
            score = self.prototypes(visual, prototypes, prototype_mask, score, grid)
        score = torch.lerp(score, native, self.anchor(score, native, grid))
        if self.high is not None:
            coarse, logits = self.high(score, native, match_layers, visual, queries, text, grid, output_size, upsampler=upsampler, rgb=rgb)
            logits = scale * logits
        else:
            coarse = score
            delta = self.decoder(scale * score, scale * native, text,
                                 ((None, layers[-2]), (None, layers[-3])), grid)
            resize = lambda z: F.interpolate(z, output_size, mode="bilinear", align_corners=False)
            logits = resize(map_grid(scale * score, grid)) + resize(delta)
        return {"logits": logits, "coarse_logits": map_grid(scale * coarse, grid),
                "native_logits": map_grid(scale * native, grid)}
