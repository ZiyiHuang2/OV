"""Controlled edge reconstruction from frozen cell means. Synthetic, not OV accuracy."""
import json
import math
from statistics import mean

import torch
from torch.nn import functional as F

from base import legacy
from evidence import Evidence
from variants import X_CONFIGS
from test_nseries import FakeEncoder


def examples(seed, count, thin=False, ring=False):
    rng = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape, generator=rng)
    y, x = torch.meshgrid(torch.arange(96)-47.5, torch.arange(96)-47.5, indexing="ij")
    theta = rand(count, 1, 1)*math.tau
    dist = x*theta.cos()+y*theta.sin()+40*rand(count, 1, 1)-20
    mask = (dist.abs() < 3 if thin else dist >= 0).float()
    if ring:
        dx, dy = 22*rand(count, 1, 1)-11, 22*rand(count, 1, 1)-11
        radius = 18+16*rand(count, 1, 1)
        mask = (((x-dx).square()+(y-dy).square()).sqrt().sub(radius).abs() < 3).float()
    background = rand(count, 3, 1, 1)*.2+.1
    foreground = rand(count, 3, 1, 1)*.2+.7
    rgb = background+(foreground-background)*mask[:, None]+.12*(rand(count, 3, 96, 96)-.5)
    # The coarse score is frozen. This probe deliberately gives an idealized
    # patch statistic to every model to isolate the operator's information limit.
    coarse = F.avg_pool2d(mask[:, None], 16)
    anchors = torch.cat((1-coarse, coarse), 1).flatten(2).transpose(1, 2)*2-1
    targets = F.avg_pool2d(mask[:, None], 4)[:, 0]
    return rgb*255, anchors, targets


def predict(model, text, data, invert=False):
    rgb, score, _ = data
    image = 255-rgb if invert else rgb
    state = model.encode(image, text)
    # Only the spatial head and optional detail correction are optimized.
    return model.decode(state, text, (24, 24), score=score)[:, 1]


def stats(z, y):
    edge = (F.max_pool2d(y[:, None], 3, 1, 1)+F.max_pool2d(-y[:, None], 3, 1, 1))[:, 0] > 0
    return dict(band_mae=float((z-(2*y-1)).abs()[edge].mean()),
                target_cells_mae=float((z-(2*y-1)).abs()[y >= .5].mean()))


def run(arm, seed, steps=60):
    torch.manual_seed(seed)
    model = Evidence(FakeEncoder(), arm, 96, 8)
    text = F.normalize(torch.randn(2, 32), dim=1)
    model.head["semantic"].requires_grad_(False)
    model.bias.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.003)
    for i in range(steps):
        data = examples(seed*1000+i, 4, thin=(i%2 == 1))
        z = predict(model, text, data)
        loss = F.mse_loss(z, 2*data[2]-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    model.eval()
    result = {}
    with torch.no_grad():
        for kind in ("edge", "stripe", "ring"):
            data = (examples(271828, 32, ring=True) if kind == "ring" else
                    examples(987654+int(kind == "stripe"), 32, kind == "stripe"))
            for invert in (False, True):
                key = kind+("_inverted" if invert else "_normal")
                result[key] = stats(predict(model, text, data, invert), data[2])
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    fixed = {}
    for kind in ("edge", "stripe", "ring"):
        _, z, y = (examples(271828, 32, ring=True) if kind == "ring" else
                 examples(987654+int(kind == "stripe"), 32, kind == "stripe"))
        pred = F.interpolate(z[:, :, 1].reshape(32, 1, 6, 6), scale_factor=4,
                             mode="bilinear", align_corners=False)[:, 0]
        fixed[kind] = stats(pred, y)
    results = {}
    for name in X_CONFIGS:
        per_seed = [run(name, s) for s in (11, 29, 47)]
        averages = {k:{m:mean(r[k][m] for r in per_seed) for m in row}
                    for k, row in per_seed[0].items()}
        results[name] = dict(mean=averages, per_seed=per_seed)
    print(json.dumps(dict(scope="synthetic 96px to 6x6 frozen means to 24x24; lower absolute error is better",
                          steps=60, seeds=[11, 29, 47], fixed_bilinear=fixed, results=results), indent=2, allow_nan=False))
