"""P01–P03. Per-image streaming. No target-dependent model or threshold selection."""
from contextlib import contextmanager
import hashlib
import time

import torch
from torch.utils.data import DataLoader

from base import legacy, read, unique
from core import map_grid
from evidence import resize
from inference import metrics, starts
from multiview import window_geometry, normalized_box

STAGES = ("native", "interaction", "gate", "cross", "final")


@contextmanager
def block_new_to_old(model, old):
    """Exact restricted K/V sum for old queries at BOTH class-mixing stages.

    Old queries depend only on their own q and old keys/values. The restricted
    operator is exactly the original module run on the old input channels.
    New queries still read all keys. No parameters or checkpoint files change.
    """
    handles = []
    def isolate(module, inputs, output):
        x, text, batch = inputs
        shape = (batch, len(text), *x.shape[1:])
        sub = x.reshape(shape)[:, :old].reshape(batch*old, *x.shape[1:])
        # Direct forward avoids recursively invoking this hook.
        restricted = module.forward(sub, text[:old], batch)
        return torch.cat((restricted.reshape(batch, old, *x.shape[1:]),
                          output.reshape(shape)[:, old:]), dim=1).reshape_as(output)
    try:
        for stage in model.head.decoder.stages:
            handles.append(stage.mix.register_forward_hook(isolate))
        if len(handles) != 2:
            raise RuntimeError("Unexpected decoder: inspect all cross-class paths")
        yield
    finally:
        for h in handles:
            h.remove()


def view(model, state, size, text, expanded, global_state=None, box=None, host=False):
    """One cached visual observation, with identical old/extended text prefix."""
    grid = state["grid"]
    def place(tensor):
        return tensor.cpu() if host else tensor

    def decode(local, words, scores):
        if not host:
            return model.decode(local, words, size, scores)
        # Mirror NModel.decode at low resolution. Never materialize a full
        # resolution global class stack on the GPU in host mode.
        scaled = scores*model.encoder.scale
        layers = local["layers"]
        delta = model.head.decoder(scaled, local["native"]*model.encoder.scale,
                                   words.float(), ((None, layers[-2]), (None, layers[-3])), grid)
        return resize(place(map_grid(scaled, grid)), size).add_(resize(place(delta), size))

    raw = state["layers"][-1]
    def cross(local, t):
        return (local["score"] if box is None else
                model.local_score(local, global_state, t, box))

    with torch.autocast(device_type=text.device.type, enabled=False):
        inter, _ = model.head.interaction(state["base"], text, grid)
        score = cross(state, text)
        out = {key: resize(place(map_grid(x*model.encoder.scale, grid)), size)
               for key, x in zip(STAGES[:-1], (state["native"], inter, state["score"], score))}
        out["final"] = decode(state, text, score)
        if expanded is not None:
            from core import cosine
            native = cosine(raw, expanded)
            z, _ = model.head.interaction(state["base"], expanded, grid)
            z = torch.lerp(z, native, model.head.anchor(z, native, grid))
            ext = dict(state, native=native, score=z)
            ext_score = cross(ext, expanded)
            out["expanded"] = decode(ext, expanded, ext_score)
            with block_new_to_old(model, len(text)):
                out["blocked"] = decode(ext, expanded, ext_score)
    return out


def trace(model, image, text, expanded, a):
    h, w = image.shape[-2:]
    g = model.encode(image, text)
    host = getattr(a, "host_maps", False)
    out = view(model, g, (h, w), text, expanded, host=host)
    if a.mode == "whole":
        return out
    if a.mode != "whole_plus_slide":
        raise ValueError("Expected whole or whole_plus_slide")
    accum = {k: torch.zeros_like(v) for k, v in out.items()}
    count = out["final"].new_zeros((1, 1, h, w), dtype=torch.float32)
    side, stride = window_geometry(h, w, a.fraction, a.window, a.stride)
    for y in starts(h, side, stride):
        for x in starts(w, side, stride):
            region = (..., slice(y, y+side), slice(x, x+side))
            box = normalized_box(y, x, side, side, h, w)[None].to(image.device)
            local = model.encode(image[region], text)
            values = view(model, local, (side, side), text, expanded, g, box, host)
            for key, t in values.items():
                accum[key][region] += t
            count[region] += 1
    if not bool((count > 0).all()):
        raise RuntimeError("Uncovered pixels")
    for key, z in out.items():
        z.add_(accum.pop(key).div_(count)).mul_(.5)
    return out


def add_cm(cm, y, pred):
    k = cm.size(0)
    cm.add_(torch.bincount(y*k+pred, minlength=k*k).reshape(k, k))


class PairHist:
    """Fixed logit-difference bins, including both tails, for approximate AUROC."""
    def __init__(self, device, bins=4096, bound=32.):
        self.bins, self.bound = bins, bound
        self.counts = torch.zeros((2, bins+2), device=device, dtype=torch.long)

    def add(self, scores, y, pair):
        pos, neg = pair
        mask = (y == pos)|(y == neg)
        x = (scores[pos]-scores[neg])[mask]
        bins = 1+((x+self.bound)*self.bins/(2*self.bound)).floor().long()
        ids = bins.clamp(0, self.bins+1)+(y[mask] == neg).long()*(self.bins+2)
        self.counts += torch.bincount(ids, minlength=self.counts.numel()).reshape_as(self.counts)

    def result(self):
        p, n = self.counts.cpu().double()
        denom = float(p.sum()*n.sum())
        auc = float((p*(n.cumsum(0)-.5*n)).sum())/denom if denom else None
        return dict(auc=auc, bins=self.bins, bound=self.bound, positive=int(p.sum()),
                    negative=int(n.sum()), tails=int((p+n)[[0, -1]].sum()))


@torch.no_grad()
def diagnose(model, data, text, device, a):
    t0 = time.perf_counter()
    classes, k = data.classes, len(text)
    extra = read(a.extra) if a.extra else []
    unique(classes+extra)
    expanded = None
    if extra:
        expanded = torch.cat((text, model.encoder.text_features(extra, legacy.PROMPTS)))
    pair = [classes.index(x) for x in a.pair] if a.pair else None
    if pair and pair[0] == pair[1]:
        raise ValueError("Duplicate pair")
    storage = torch.device("cpu") if a.host_maps else device
    def matrix(n=k):
        return torch.zeros(n, n, dtype=torch.long, device=storage)
    cm = {s: matrix() for s in STAGES}
    hist = {s: PairHist(storage) for s in STAGES}
    biases = {str(b): matrix() for b in a.biases}
    extra_cm = {s: matrix(k+1) for s in ("expanded", "blocked")}
    old_only = matrix()
    pixels = 0
    drift = 0.
    changed = 0
    max_gap = 0.
    ids, digests = hashlib.sha256(), hashlib.sha256()
    for im, label, sids, sha in DataLoader(data, batch_size=1, num_workers=a.workers):
        im = im.to(device)
        y = label[0].to(storage)
        valid = y != data.ignore
        y = y[valid]
        ids.update((sids[0]+"\n").encode())
        digests.update(bytes.fromhex(sha[0]))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.precision == "bf16"):
            out = trace(model, im, text, expanded, a)
        for name, z in out.items():
            if not torch.isfinite(z).all():
                raise FloatingPointError(name)
        for name in STAGES:
            z = out[name][0, :, valid]
            add_cm(cm[name], y, z.argmax(0))
            if pair:
                hist[name].add(z, y, pair)
        final = out["final"][0, :, valid]
        if pair:
            for b in a.biases:
                z = final.clone()
                z[pair[0]] += b
                add_cm(biases[str(b)], y, z.argmax(0))
        if extra:
            restricted = out["blocked"][:, :k]
            gap = float((restricted-out["final"]).abs().max())
            max_gap = max(max_gap, gap)
            torch.testing.assert_close(restricted, out["final"], atol=2e-4, rtol=1e-5)
            old = out["expanded"][0, :k, valid]
            drift += float((old-final).abs().sum())
            changed += int((old.argmax(0) != final.argmax(0)).sum())
            pixels += y.numel()
            add_cm(old_only, y, old.argmax(0))
            for name in extra_cm:
                add_cm(extra_cm[name], y, out[name][0, :, valid].argmax(0).clamp_max(k))
            del restricted, old
        del z, final, out
    result = {name: metrics(m.cpu(), classes) for name, m in cm.items()}
    report = dict(result["final"], stages=result, images=len(data), mode=a.mode, rotations=[0],
                window=a.window, stride=a.stride, fraction=a.fraction,
                ordered_ids_sha256=ids.hexdigest(), target_data_sha256=digests.hexdigest(),
                manifest_sha256=data.manifest_sha256, vocab_sha256=data.vocab_sha256)
    if pair:
        report.update(pair=a.pair, histograms={s: h.result() for s, h in hist.items()},
                      diagnostic_only_bias={b: metrics(m.cpu(), classes) for b, m in biases.items()})
    if extra:
        # All new predictions count as a separate outcome; do not score their
        # semantic correctness with an old-only ground truth.
        report["intervention"] = {
            "extra": extra, "P0": "stages.final", "P2_old_only": metrics(old_only.cpu(), classes),
            "P1_full_confusion_extra_last": extra_cm["expanded"].cpu().tolist(),
            "P3_blocked_confusion_extra_last": extra_cm["blocked"].cpu().tolist(),
            "old_logit_mae": drift/max(1, pixels*k), "blocked_max_abs": max_gap,
            "old_argmax_flip_fraction": changed/max(1, pixels)}
    report["host_maps"] = a.host_maps
    report["seconds"] = time.perf_counter()-t0
    return report
