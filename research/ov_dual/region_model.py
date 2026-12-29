"""Frozen DINO.txt proposals and a masked last-block CLIP readout."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from core import cosine, map_grid


@torch.no_grad()
def clip_prefix(tower, images):
    """Same RGB/position processing as DualPatchSegmenter, stop before block 12."""
    visual = tower.clip.visual
    x = visual.conv1((tower.resize_rgb(images) - tower.clip_mean) / tower.clip_std)
    batch, width, h, w = x.shape
    pos = visual.positional_embedding
    side = math.isqrt(len(pos) - 1)
    if (h, w) != (side, side):
        grid = pos[1:].T.reshape(1, width, side, side)
        grid = F.interpolate(grid, (h, w), mode="bicubic", align_corners=False)
        pos = torch.cat((pos[:1], grid.flatten(2)[0].T))
    cls = visual.class_embedding.expand(batch, 1, width)
    x = visual.ln_pre(torch.cat((cls, x.flatten(2).transpose(1, 2)), 1) + pos)
    return visual.transformer.resblocks[:-1](x.transpose(0, 1))


def region_delta(tower, prefix, masks, text):
    """BNK mask probabilities. One CLS per class plus a uniform reference.

    Use patch keys only for both reads. Removing the uniform read's logits
    subtracts the image-wide CLIP prior and gives zero for flat proposals.
    """
    visual = tower.clip.visual
    block = visual.transformer.resblocks[-1]
    b, n, k = masks.shape
    if prefix.shape[:2] != (n + 1, b):
        raise ValueError("CLIP and DINO grids differ")
    bias = masks.transpose(1, 2).clamp_min(1e-8).log()
    bias = F.pad(bias, (0, 0, 0, 1)).repeat_interleave(block.attn.num_heads, dim=0)
    x = block.ln_1(prefix)
    query = x[:1].expand(k + 1, -1, -1)
    read = block.attn(query, x[1:], x[1:], attn_mask=bias, need_weights=False)[0]
    x = prefix[:1] + read
    x = x + block.mlp(block.ln_2(x))
    embeddings = visual.ln_post(x.transpose(0, 1)) @ visual.proj
    with torch.autocast(device_type=x.device.type, enabled=False):
        embeddings = F.normalize(embeddings.float(), dim=-1)
        relative = (embeddings[:, :-1] - embeddings[:, -1:]) @ text.float().T
        return (masks.float() @ relative) * tower.clip.logit_scale.exp().clamp(max=100)


class RegionModel(nn.Module):
    def __init__(self, encoder, clip_path, size, variant):
        super().__init__()
        if variant not in ("R0", "R1"):
            raise ValueError(variant)
        self.encoder, self.size, self.variant = encoder, size, variant
        if variant == "R1":
            from clip_dinov3.model import DualPatchSegmenter
            self.clip_tower = DualPatchSegmenter(clip_path, None, size).requires_grad_(False)

    @torch.no_grad()
    def forward(self, images, bank):
        text, clip_text = bank
        raw, _, grid = self.encoder(images, self.size)
        scores = self.encoder.scale * cosine(raw, text).float()
        native = map_grid(scores, grid)
        if self.variant == "R1":
            prefix = clip_prefix(self.clip_tower, images)
            scores = scores + region_delta(self.clip_tower, prefix, scores.softmax(-1), clip_text)
        coarse = map_grid(scores, grid)
        logits = F.interpolate(coarse, images.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": logits, "coarse_logits": coarse, "native_logits": native}
