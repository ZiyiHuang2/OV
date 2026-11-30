"""B0 inference with independently specified CLIP and DINO views."""

from itertools import product

import torch
from torch.nn import functional as F


VIEW_MODES = {
    "whole": (False, False),
    "clip_whole_dino_sliding": (False, True),
    "clip_sliding_dino_whole": (True, False),
    "sliding": (True, True),
}
OUTPUT_BLEND = "whole_plus_sliding"


def window_starts(length, window, stride):
    if length <= window:
        return [0]
    last = length - window
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def windows(shape, window, stride):
    h, w = shape
    if not 0 < stride <= window:
        raise ValueError("Require 0 < stride <= window")
    return [(y, x, min(y + window, h), min(x + window, w))
            for y, x in product(window_starts(h, window, stride), window_starts(w, window, stride))]


def sample_window_tokens(tokens, grid, image_shape, window):
    """Map crop patch centers to the full view, without changing feature channels."""
    y, x, y1, x1 = window
    h, w = image_shape
    gh, gw = grid
    if window == (0, 0, h, w):
        return tokens
    ys = (y + (torch.arange(gh, device=tokens.device, dtype=tokens.dtype) + .5) * (y1 - y) / gh) * (2 / h) - 1
    xs = (x + (torch.arange(gw, device=tokens.device, dtype=tokens.dtype) + .5) * (x1 - x) / gw) * (2 / w) - 1
    sy, sx = torch.meshgrid(ys, xs, indexing="ij")
    locations = torch.stack((sx, sy), dim=-1).unsqueeze(0).expand(len(tokens), -1, -1, -1)
    field = tokens.transpose(1, 2).reshape(len(tokens), -1, gh, gw)
    return F.grid_sample(field, locations, mode="bilinear", padding_mode="border",
                         align_corners=False).flatten(2).transpose(1, 2)


def b0_scores(model, clip_tokens, dino_tokens, text, shape):
    side = model.size // 16
    return model.core(clip_tokens, dino_tokens, text, model.clip.logit_scale.exp().float(),
                      (side, side), shape)["logits"]


@torch.inference_mode()
def predict_views(model, image, text, mode, window_size, stride):
    """Accumulate unweighted window logits on the native image grid."""
    if image.ndim != 4 or len(image) != 1:
        raise ValueError("Views evaluation requires an image batch of one")
    if mode == "whole":
        return model(image, text)["logits"], {"clip": 1, "dino": 1}
    if mode == OUTPUT_BLEND:
        whole = model(image, text)["logits"]
        sliding, calls = window_scores(model, image, text, True, True, window_size, stride)
        return torch.lerp(whole, sliding, .5), {tower: count + 1 for tower, count in calls.items()}
    slide_clip, slide_dino = VIEW_MODES[mode]
    return window_scores(model, image, text, slide_clip, slide_dino, window_size, stride)


def window_scores(model, image, text, slide_clip, slide_dino, window_size, stride):
    shape = image.shape[-2:]
    whole_clip = whole_dino = None
    if not (slide_clip and slide_dino):
        whole_rgb = model.resize_rgb(image)
        if not slide_clip:
            whole_clip = model.clip_tokens(whole_rgb)[:, 1:].float()
        if not slide_dino:
            whole_dino = model.dino_tokens(whole_rgb).float()

    h, w = shape
    side = model.size // 16
    scores = image.new_zeros((1, len(text), h, w), dtype=torch.float32)
    counts = image.new_zeros((1, 1, h, w), dtype=torch.int32)
    tiles = windows(shape, window_size, stride)
    for tile in tiles:
        y, x, y1, x1 = tile
        rgb = model.resize_rgb(image[..., y:y1, x:x1])
        clip_tokens = (model.clip_tokens(rgb)[:, 1:].float() if slide_clip
                       else sample_window_tokens(whole_clip, (side, side), shape, tile))
        dino_tokens = (model.dino_tokens(rgb).float() if slide_dino
                       else sample_window_tokens(whole_dino, (side, side), shape, tile))
        scores[..., y:y1, x:x1] += b0_scores(model, clip_tokens, dino_tokens, text, (y1 - y, x1 - x))
        counts[..., y:y1, x:x1] += 1
    return scores / counts, {"clip": len(tiles) if slide_clip else 1,
                             "dino": len(tiles) if slide_dino else 1}
