"""Label geometry only. No learned scores, no target data, no accuracy estimate."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from base import legacy
from multiview import train_collate

VIEWS = ("global", "local")


def geometry(label, mass, ignore, purity):
    """One view. mass [grid_h*grid_w,C] is computed before resizing labels."""
    h, w = label.shape[0]//16, label.shape[1]//16
    if label.shape != (16*h, 16*w) or mass.size(0) != h*w:
        raise ValueError("Expected a patch-aligned view")
    target = F.interpolate(label[None, None].float(), (4*h, 4*w),
                           mode="nearest-exact")[0, 0].long()
    frac, cls = mass.max(-1)
    anchors = cls.masked_fill(frac < purity, -1).reshape(1, 1, h, w)
    ids = F.unfold((anchors+1).float(), 3, padding=1).view(1, 9, h, w)-1
    ok = F.interpolate(ids, scale_factor=4)[0] == target[None]
    legal = F.interpolate(F.unfold(torch.ones_like(anchors).float(), 3, padding=1)
                          .reshape(1, 9, h, w), scale_factor=4)[0].bool()
    # For a displacement bounded by half a coarse cell, each axis crosses
    # at most one knot (the central anchor). Bilinear maxima lie at corners
    # of the resulting rectangles, including corners on the knot.
    y, x = torch.meshgrid(torch.arange(4*h), torch.arange(4*w), indexing="ij")
    py, px = (y%4-1.5)/4, (x%4-1.5)/4
    offsets = torch.arange(-1, 2)[:, None, None]
    def kernels(d, center, count):
        def axis(v):
            pos = (center+v).clamp(0, count-1)-center
            return (1-(pos-offsets).abs()).clamp_min(0)
        return [axis(d-.5), axis(torch.zeros_like(d)), axis(d+.5)]
    peak = torch.zeros_like(py)
    for ky in kernels(py, y//4, h):
        for kx in kernels(px, x//4, w):
            weights = (ky[:, None]*kx[None, :]).flatten(0, 1)
            peak = torch.maximum(peak, (weights*ok).sum(0))
    # XP retains 5% uniform. A free simplex has supremum 1 if any neighbor matches.
    floor = .05*ok.sum(0)/legal.sum(0)
    flexible = ok.any(0).float()
    point = .95*peak+floor
    result = {}
    for c in label.unique().tolist():
        if c == ignore:
            continue
        select = target == c
        result[c] = Counter(sites=int(select.sum()), views_with_gt=1,
                            sampled_views=int(select.any()),
                            center=int((select & ok[4]).sum()),
                            supported=int((select & ok.any(0)).sum()),
                            informative=int((select & ok.any(0) & (legal & ~ok).any(0)).sum()),
                            limited_at_half=int((select & (flexible >= .5) & (point < .5)).sum()),
                            max_mass_flexible=float(flexible[select].sum()),
                            max_mass_point=float(point[select].sum()))
    return result


def format_counts(table):
    out = {}
    for name, counts in table.items():
        n = counts["sites"]
        out[name] = dict(counts)
        for key in ("center", "supported", "informative", "limited_at_half",
                    "max_mass_flexible", "max_mass_point"):
            out[name][key+"_mean"] = counts[key]/n if n else None
    return out


def synthetic(purity):
    y, x = torch.meshgrid(torch.arange(384), torch.arange(384), indexing="ij")
    masks = {"diagonal_abs_lt4": (x-y).abs() < 4, "diagonal_abs_lt17": (x-y).abs() < 17,
             "block_10px": (x >= 191)&(x < 201)&(y >= 191)&(y < 201),
             "offset_edge": x >= 87, "aligned_edge": x >= 96}
    results = {}
    from multiview import patch_fractions
    for name, mask in masks.items():
        label = mask.long()
        mass = patch_fractions(label, (24, 24), 2, 255)
        results[name] = geometry(label, mass, 255, purity)[1]
    return format_counts(results)


def source(path, count, seed, purity):
    data = legacy.ManifestData(path, "train")
    indices = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))[:count]
    tables = {v:{} for v in VIEWS}
    for i in indices.tolist():
        b = train_collate([data[i]], size=384, classes=len(data.classes), ignore=data.ignore,
                          seed=seed, epoch=0, augment="none", alignment=True)
        for v in VIEWS:
            stats = geometry(b[v+"_label"][0], b[v+"_mass"][0], data.ignore, purity)
            for c, row in stats.items():
                tables[v].setdefault(data.classes[c], Counter()).update(row)
    return dict(manifest=data.manifest_sha256, seed=seed, images=len(indices),
                **{v:format_counts(tables[v]) for v in VIEWS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", type=Path)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--purity", type=float, default=.75)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.samples < 1 or not .5 < a.purity <= 1:
        p.error("Invalid count or purity")
    torch.set_num_threads(2)
    data = source(a.source_manifest, a.samples, a.seed, a.purity) if a.source_manifest else synthetic(a.purity)
    print(json.dumps(dict(scope="source train" if a.source_manifest else "synthetic masks",
                          purity=a.purity, results=data), ensure_ascii=False, indent=2))
