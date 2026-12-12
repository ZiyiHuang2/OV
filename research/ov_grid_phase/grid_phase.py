"""Frozen A04-P10: measure grid sensitivity and fuse registered residuals."""
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ov_transfer_next"))
from next_core import cosine, map_grid

SIZE = 384
PHASES = (0, 4, 8, 12)
CONTROL = 16


def local_detail(delta):
    """Normalize exp(delta) to unit mean per class and 4x4 decoder block."""
    b, k, h, w = delta.shape
    x = delta.reshape(b, k, h//4, 4, w//4, 4)
    offset = x.logsumexp((3, 5), keepdim=True) - math.log(16)
    return (x - offset).reshape_as(delta)


def translate(rgb, shift):
    """Move content down and right without wrapping the opposite border."""
    if not shift:
        return rgb
    return F.pad(rgb, (shift, 0, shift, 0), mode="reflect")[..., :SIZE, :SIZE]


def registration(size, shift, device):
    """Sample the translated view at original pixel centers plus the displacement."""
    if not shift:
        return None, torch.ones(size, dtype=torch.bool, device=device)
    y, x = [(torch.arange(n, device=device, dtype=torch.float32) + .5) / n
            + shift / SIZE for n in size]
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = 2 * torch.stack((xx, yy), -1) - 1
    return grid, (yy < 1) & (xx < 1)


def render(x, size, grid):
    if grid is None:
        return F.interpolate(x, size, mode="bilinear", align_corners=False)
    return F.grid_sample(x, grid.expand(len(x), -1, -1, -1),
                         mode="bilinear", padding_mode="border", align_corners=False)


def fuse_pair(b0, d0, base, d, valid):
    if d0 is None:
        return torch.where(valid, .5*(b0+base), b0)
    return torch.where(valid, .5*(b0+base+d0+d), b0+d0)


class GridPhaseA04(nn.Module):
    """One shared backbone per view. Keep the COCO coarse path and only the G decoder."""
    def __init__(self, grouped, coco):
        super().__init__()
        if grouped.encoder is not coco.encoder or any(
            m.arm != "A04-P10" or m.tune != "frozen" or m.size != SIZE for m in (grouped, coco)
        ):
            raise ValueError("Expected two frozen 384 A04-P10 heads sharing one encoder")
        self.encoder = grouped.encoder
        self.g = grouped.head.legacy
        c = coco.head.legacy
        self.c_adapter, self.c_interaction, self.c_anchor = c.adapter, c.interaction, c.anchor
        self.requires_grad_(False)
        self.eval()

    def view(self, rgb, text, controls, coarse_only):
        features = self.encoder.backbone.get_intermediate_layers(
            rgb, n=list(self.encoder.layers), norm=True)
        layers = tuple(x.float() for x in features)
        raw, grid = layers[-1], (24, 24)
        scale, native = self.encoder.scale, cosine(raw, text)

        def coarse(adapter, interaction, anchor):
            base, _ = adapter(raw, layers)
            score, _ = interaction(base, text, grid)
            return scale * torch.lerp(score, native, anchor(score, native, grid))

        g = coarse(self.g.adapter, self.g.interaction, self.g.anchor)
        c = coarse(self.c_adapter, self.c_interaction, self.c_anchor)
        if coarse_only:
            return map_grid(g, grid), map_grid(c, grid), None, None

        def decode(late, early):
            guides = ((None, late), (None, early))
            return local_detail(self.g.decoder(g, scale*native, text, guides, grid))

        detail = decode(layers[-2], layers[-3])
        wrong = None
        if controls:
            def move(x):
                return x.unflatten(1, grid).roll((12, 12), (1, 2)).flatten(1, 2)
            wrong = decode(move(layers[-2]), move(layers[-3]))
        return map_grid(g, grid), map_grid(c, grid), detail, wrong

    def aligned(self, rgb, text, size, shift, wrong_guide=False, coarse_only=False):
        g, c, detail, wrong = self.view(translate(rgb, shift), text, wrong_guide, coarse_only)
        grid, valid = registration(size, shift, rgb.device)
        base = .5 * (render(g, size, grid) + render(c, size, grid))
        d = None if coarse_only else render(detail, size, grid)
        return base, d, valid, render(wrong, size, grid) if wrong_guide else None

    @torch.inference_mode()
    def forward(self, images, bank, *, coarse_only=False):
        """The selected two-view prototype uses only the original and half-patch views."""
        size = images.shape[-2:]
        rgb = self.encoder.preprocess(images, SIZE)
        b0, d0, _, _ = self.aligned(rgb, bank[0], size, 0, coarse_only=coarse_only)
        b8, d8, valid, _ = self.aligned(rgb, bank[0], size, 8, coarse_only=coarse_only)
        return {"logits": fuse_pair(b0, d0, b8, d8, valid)}

    def readouts(self, images, bank, *, pairs_only=False):
        """Stream native-resolution logits. Single shifted views require common support."""
        size = images.shape[-2:]
        rgb = self.encoder.preprocess(images, SIZE)
        shifts = (0, 8, CONTROL) if pairs_only else PHASES + (CONTROL,)
        for s in shifts:
            base, d, valid, wrong = self.aligned(rgb, bank[0], size, s, wrong_guide=not pairs_only)
            yield f"base_{s}", base
            yield f"local_{s}", base + d
            if wrong is not None:
                yield f"wrong_guide_{s}", base + wrong
            if s == 0:
                b0, d0 = base, d
            if s in (8, CONTROL):
                yield f"pair_detail_{s}", b0 + torch.where(valid, .5*(d0+d), d0)
                pair_base = fuse_pair(b0, None, base, None, valid)
                yield f"pair_base_{s}", pair_base
                yield f"pair_base_local0_{s}", pair_base + d0
                yield f"pair_all_{s}", fuse_pair(b0, d0, base, d, valid)
            if pairs_only or s == CONTROL:
                continue
            if s == 0:
                count = valid.float()
                total_b, total_d = base.clone(), d.clone()
            else:
                count += valid
                total_d += d * valid
                total_b += base * valid
        if not pairs_only:
            yield "mean_base", total_b / count
            yield "mean_base_local0", total_b / count + d0
            yield "mean_all", total_b / count + total_d / count
            yield "mean_detail", b0 + total_d / count
