"""X-series operators. A shared 4x grid, nine class-independent weights per site."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def bounded_sample(phase, valid, delta):
    """Bilinear sampling via local weights; dy,dx are bounded in coarse cells.

    |phase/2| <= 3/8, |delta| <= 1/2, so at most the immediate ring is needed.
    Output matches border-clamped grid_sample plus a shared uniform component.
    """
    _, _, h, w = delta.shape
    origin = torch.stack(torch.meshgrid(torch.arange(h, device=delta.device)//4,
                                        torch.arange(w, device=delta.device)//4, indexing="ij"))
    pos = origin + .5*phase.repeat(1, h//4, w//4) + delta
    y = pos[:, 0].clamp(0, h//4-1)-origin[0]
    x = pos[:, 1].clamp(0, w//4-1)-origin[1]
    axis = torch.arange(-1, 2, device=delta.device)[None, :, None, None]
    wy = (1-(y[:, None]-axis).abs()).clamp_min(0)
    wx = (1-(x[:, None]-axis).abs()).clamp_min(0)
    kernel = (wy[:, :, None]*wx[:, None]).flatten(1, 2)
    return .95*kernel + .05*valid/valid.sum(1, keepdim=True)


def compare_neighbors(q, k):
    """Fine queries [B,D,4H,4W] vs coarse keys [B,D,H,W], no [B,P,9,D]."""
    b, d, h, w = k.shape
    cells = q.reshape(b, d, h, 4, w, 4).permute(0, 2, 4, 3, 5, 1).reshape(b, h*w, 16, d)
    keys = F.unfold(k, 3, padding=1).reshape(b, d, 9, h*w).permute(0, 3, 1, 2)
    dots = cells @ keys
    return dots.reshape(b, h, w, 4, 4, 9).permute(0, 5, 1, 3, 2, 4).reshape(b, 9, 4*h, 4*w)


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class SelectiveContext(nn.Module):
    """Spatial selection between local and dilated depthwise responses."""
    def __init__(self, width):
        super().__init__()
        self.local = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.wide = nn.Conv2d(width, width, 7, padding=9, dilation=3, groups=width)
        self.gate = nn.Conv2d(4, 2, 3, padding=1)

    def forward(self, x):
        a = self.local(x)
        b = self.wide(a)
        stats = torch.cat([v for z in (a, b)
                           for v in (z.mean(1, keepdim=True), z.amax(1, keepdim=True))], 1)
        g = self.gate(stats).softmax(1)
        return x + a*g[:, :1] + b*g[:, 1:]


class SpatialReadout(nn.Module):
    """All variants start from the same geometric kernel, including the edges."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.stem = nn.Sequential(nn.Conv2d(13, 32, 3, padding=1), nn.GELU())
        if mode in ("conv", "select"):
            self.out = zero(nn.Conv2d(32, 9, 3, padding=1))
            self.context = SelectiveContext(32) if mode == "select" else nn.Identity()
        elif mode == "similarity":
            self.query = zero(nn.Conv2d(32, 16, 1, bias=False))
            self.key = nn.Conv2d(32, 16, 1, bias=False)
        elif mode == "point":
            self.out = zero(nn.Conv2d(32, 2, 3, padding=1))
        else:
            raise ValueError(mode)

    def forward(self, inputs, phase, valid, prior):
        x = self.stem(inputs)
        if self.mode == "point":
            return bounded_sample(phase, valid, .5*self.out(x).tanh())
        if self.mode == "similarity":
            q = self.query(x)
            k = self.key(F.avg_pool2d(x, 4))
            scores = compare_neighbors(q, F.normalize(k, dim=1, eps=1e-6))
        else:
            scores = self.out(self.context(x))
        logits = scores + prior.clamp_min(1e-12).log()
        return logits.masked_fill(valid == 0, -torch.inf).softmax(1)


class DetailResidual(nn.Module):
    """Bounded text-specific detail on the 4x grid. No competing class input."""
    def __init__(self, dim, width=16, magnitude=False):
        super().__init__()
        self.magnitude = magnitude
        self.pixels = nn.PixelUnshuffle(4)
        self.encode = nn.Sequential(nn.Conv2d(48, width, 3, padding=1, bias=False), nn.GELU())
        self.text = zero(nn.Linear(dim, width, bias=False))

    def forward(self, rgb, text, grid):
        h, w = grid
        # Match the image observed by the encoder, even in whole-image eval.
        x = F.interpolate(rgb.float()/255., (16*h, 16*w), mode="bilinear",
                          align_corners=False, antialias=True)
        highpass = x - F.avg_pool2d(x, 16).repeat_interleave(16, -2).repeat_interleave(16, -1)
        # Only this correction is invariant to additive per-channel constants
        # and full contrast inversion. The semantic and kernel paths are not.
        if self.magnitude:
            highpass = highpass.abs()
        detail = self.encode(self.pixels(highpass))
        t = self.text(F.normalize(text.float(), dim=-1))
        score = torch.einsum("bdhw,kd->bkhw", detail, t)/math.sqrt(t.size(-1))
        correction = score.tanh()
        mean = F.avg_pool2d(correction, 4)
        return correction-F.interpolate(mean, scale_factor=4, mode="nearest")
