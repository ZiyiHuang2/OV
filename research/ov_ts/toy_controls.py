"""Paired augmentation controls. Only the foreground channel is supervised and tested."""
import argparse
import json
from statistics import mean, stdev

import torch
import torch.nn.functional as F

from toy_edges import Evidence, FakeEncoder, examples, predict, stats

SEEDS = (11, 29, 47)
ARMS = ("XQ", "XQ-R", "XQ-A")
STEPS = 60


def fit(arm, seed, augment, steps=STEPS):
    # Preserve the exact v1.3 initialization and sample order. The coin flips use
    # a private generator to avoid changing weights or the training examples.
    torch.manual_seed(seed)
    model = Evidence(FakeEncoder(), arm, 96, 8)
    text = F.normalize(torch.randn(2, 32), dim=1)
    rng = torch.Generator().manual_seed(800000+seed)
    model.head["semantic"].requires_grad_(False)
    model.bias.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.003)
    for i in range(steps):
        rgb, scores, y = examples(seed*1000+i, 4, thin=i%2 == 1)
        if augment:
            flip = torch.rand(4, 1, 1, 1, generator=rng) < .5
            rgb = torch.where(flip, 255-rgb, rgb)
        z = predict(model, text, (rgb, scores, y))
        opt.zero_grad(set_to_none=True)
        F.mse_loss(z, 2*y-1).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return model.eval(), text


@torch.no_grad()
def evaluate(model, text):
    rows = {}
    for kind, data in (("edge", examples(987654, 32)),
                       ("stripe", examples(987655, 32, thin=True)),
                       ("ring", examples(271828, 32, ring=True))):
        for inv in (False, True):
            key = kind + ("_inverted" if inv else "_normal")
            z = predict(model, text, data, inv)
            rows[key] = stats(z, data[2])
            rows[key]["target_recall"] = float((z[data[2] >= .5] >= 0).float().mean())
    # Counterfactual negatives. Keep the visible stripe/ring texture, remove
    # all positive anchors. Test the sole supervised channel at a fixed zero cut.
    images = torch.cat((examples(123456, 32, thin=True)[0], examples(314159, 32, ring=True)[0]))
    for inv, rgb in (("normal", images), ("inverted", 255-images)):
        state = model.encode(rgb, text)
        for deficit in (.125, .5, 1., 2.):
            scores = torch.full_like(state["score"], -deficit)
            scores[..., 0] = deficit
            z = model.decode(state, text, (24, 24), score=scores)[:, 1]
            alarm = (z >= 0).flatten(1)
            rows[f"decoy_{inv}_{deficit}"] = dict(
                pixel_fpr=float(alarm.float().mean()),
                image_fpr=float(alarm.any(1).float().mean()))
    return rows


def summary(rows):
    def describe(values):
        return dict(mean=mean(values), sample_sd=stdev(values))
    return {task: {metric: describe([r[task][metric] for r in rows])
                   for metric in metrics} for task, metrics in rows[0].items()}


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, choices=(60, 300), default=STEPS)
    args = parser.parse_args()
    results = {}
    for arm in ARMS:
        for augment in (False, True):
            runs = [evaluate(*fit(arm, seed, augment, args.steps)) for seed in SEEDS]
            results[arm+("+flip" if augment else "")] = dict(per_seed=runs, summary=summary(runs))
    print(json.dumps(dict(seeds=SEEDS, steps=args.steps, train_inversion_probability=[0., .5],
                          scope="synthetic; foreground >= 0; 32 positive and 64 decoy images per condition",
                          results=results), indent=2, allow_nan=False))
