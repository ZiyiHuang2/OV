"""Reconstruct C1 class scores using one DINO-conditioned sampling field."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def bilinear(scores, size):
    return F.interpolate(scores, size, mode="bilinear", align_corners=False)


class SharedScoreReassembly(nn.Module):
    """Apply identical local bilinear weights to every vocabulary channel.

    The head predicts a bounded displacement in coarse-patch units. At each
    output pixel, the displaced coordinate defines up to four sampling weights.
    It receives neither class logits nor text embeddings as guidance.
    """

    def __init__(self, guide_width, hidden=32, radius=1.0):
        super().__init__()
        if guide_width < 1 or hidden < 1 or not math.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid reassembly width or radius")
        self.radius = float(radius)
        self.offsets = nn.Sequential(
            nn.Conv2d(guide_width, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 2, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.offsets[-1].weight)
        nn.init.zeros_(self.offsets[-1].bias)

    def forward(self, scores, guide, size):
        if scores.ndim != 4 or guide.ndim != 4 or scores.shape[0] != guide.shape[0] or scores.shape[2:] != guide.shape[2:]:
            raise ValueError("Scores and guidance must share a batch and patch grid")
        height, width = scores.shape[-2:]
        out_height, out_width = size
        source_y = (torch.arange(out_height, device=scores.device, dtype=scores.dtype) + .5) * (2. / out_height) - 1.
        source_x = (torch.arange(out_width, device=scores.device, dtype=scores.dtype) + .5) * (2. / out_width) - 1.
        yy, xx = torch.meshgrid(source_y, source_x, indexing="ij")
        identity = torch.stack((xx, yy), dim=-1).expand(scores.shape[0], -1, -1, -1)
        units = scores.new_tensor((2. * self.radius / width, 2. * self.radius / height))
        offset = bilinear(self.offsets(guide), size).tanh().permute(0, 2, 3, 1) * units
        shifted = F.grid_sample(scores, identity + offset, padding_mode="border", align_corners=False)
        reference = F.grid_sample(scores, identity, padding_mode="border", align_corners=False)
        # Keep the zero-initialized endpoint exactly equal to the archived interpolation.
        return bilinear(scores, size) + (shifted - reference)
