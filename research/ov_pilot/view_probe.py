"""Paired source-validation crop study. No model selection, adaptation or target labels."""
import hashlib

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

from base import legacy
from core import map_grid
from multiview import normalized_box, pull_global, window_geometry
from query_eval import boundary_band


def crop_pair(image, sample_id, seed, size, fraction=.5, window=512):
    """L and H share the exact same original pixels, field of view and output grid."""
    _, h, w = image.shape
    side, _ = window_geometry(h, w, fraction, window)
    digest = hashlib.sha256(f"{seed}:0:{sample_id}".encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
    y = int(torch.randint(h-side+1, (), generator=rng))
    x = int(torch.randint(w-side+1, (), generator=rng))
    region = (slice(y, y+side), slice(x, x+side))
    high = image[(slice(None), *region)].float()[None]
    # Match the global sampling density per axis, never invent extra samples.
    low_size = tuple(min(side, max(1, round(size*side/n))) for n in (h, w))
    low = F.interpolate(high, low_size, mode="bilinear", align_corners=False,
                        antialias=True) if low_size != (side, side) else high
    return high, low, region, normalized_box(y, x, side, side, h, w)[None]


def masks_for(label, region, ignore):
    valid = label != ignore
    edge = boundary_band(label, valid)
    # Label components before cropping. A clipped large region must not become a small object.
    y = label.numpy()
    small = np.zeros_like(y, dtype=bool)
    for c in np.unique(y[region]):
        if c == ignore:
            continue
        ids, _ = ndimage.label(y == c)
        area = np.bincount(ids.ravel())
        small |= (ids > 0) & (area[ids] < 256)
    return {"all": valid[region], "band": edge[region], "interior": (valid & ~edge)[region],
            "lt256": torch.from_numpy(small[region])}


def predict(model, image, text, side, box=None):
    """Same native readout for both modes. N00 adds its gated and decoded stages."""
    state = model.encode(image, text)
    grid = state["grid"]
    out_size = (model.size, model.size) if box is not None else (side, side)

    def align(x):
        if box is not None:
            x = pull_global(x, box, (side, side))
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite observation")
        return x[0].cpu()

    def resize(x):
        return align(F.interpolate(map_grid(x, grid), out_size, mode="bilinear", align_corners=False))

    with torch.autocast(device_type=image.device.type, enabled=False):
        if "native" not in state:
            return {"native": resize(state["score"])}
        return {"native": resize(model.encoder.scale*state["native"]),
                "gated": resize(model.encoder.scale*state["score"]),
                "decoded": align(model.decode(state, text, out_size))}


def differences(a, b, y, valid, classes):
    """Paired decisions. No ties are dropped. The original argmax class order is used."""
    n = len(classes)
    gt, old, new = y[valid], a[valid], b[valid]
    def matrix(pred):
        return torch.bincount(n*gt+pred, minlength=n*n).reshape(n, n)
    return matrix(old), matrix(new), torch.bincount(
        gt[(old != gt) & (new == gt)], minlength=n), torch.bincount(
        gt[(old == gt) & (new != gt)], minlength=n)


class Pair:
    def __init__(self, classes):
        self.classes = classes
        k = len(classes)
        self.cm = torch.zeros(2, k, k, dtype=torch.long)
        self.flips = torch.zeros(2, k, dtype=torch.long)
        self.crops = []

    def add(self, a, b, y, mask):
        old, new, fixed, broken = differences(a, b, y, mask, self.classes)
        self.cm += torch.stack([old, new])
        self.flips += torch.stack([fixed, broken])
        self.crops.append((int(mask.sum()), int(fixed.sum()), int(broken.sum())))

    def result(self, seed):
        k = len(self.classes)
        names = self.classes
        a, b = (legacy.metrics(m, names) for m in self.cm)
        fixed, broken = self.flips.sum(1).tolist()
        support = int(self.cm[0].sum())
        assert self.cm[1].diag().sum()-self.cm[0].diag().sum() == fixed-broken
        nonempty = np.array([row for row in self.crops if row[0]], dtype=np.int64)
        interval = None
        if len(nonempty) >= 2:
            # Resample images, never individual pixels. Keep both predictions paired.
            rng = np.random.default_rng(seed)
            values = []
            for _ in range(20):
                idx = rng.integers(len(nonempty), size=(50, len(nonempty)))
                n, f, h = nonempty[idx].sum(axis=1).T
                values.extend(100*(f-h)/n)
            interval = np.percentile(values, [2.5, 97.5]).tolist()
        by_class = {}
        for i in range(k):
            name = names[i]
            by_class[name] = dict(gt=a["gt_pixels"][name], fixed=int(self.flips[0, i]),
                                  broken=int(self.flips[1, i]), iou_before=a["class_iou"][name],
                                  iou_after=b["class_iou"][name])
        return dict(images=len(nonempty), pixels=support, fixed=fixed, broken=broken,
                    net_accuracy_pp=100*(fixed-broken)/support if support else None,
                    accuracy_delta_image_bootstrap95_pp=interval,
                    miou_before=a["miou_percent"], miou_after=b["miou_percent"],
                    miou_delta_pp=b["miou_percent"]-a["miou_percent"] if support else None,
                    per_class=by_class)


def trace_recoveries(old, new, gated, decoded, truth, mask):
    """Follow only the exact sites newly recovered by the native high-detail crop."""
    fixed = mask & (old != truth) & (new == truth)
    g = gated == truth
    d = decoded == truth
    return dict(native_fixed=int(fixed.sum()),
                retained_both=int((fixed & g & d).sum()),
                lost_at_decoder=int((fixed & g & ~d).sum()),
                recovered_by_decoder=int((fixed & ~g & d).sum()),
                lost_both=int((fixed & ~g & ~d).sum()))


@torch.no_grad()
def observe(model, data, text, device, count, seed, precision="bf16"):
    if model.training or count < 1 or len(text) != len(data.classes):
        raise ValueError("Use eval mode, a positive count and the source validation vocabulary")
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed))[:count]
    table, records, trace = {}, [], {}
    for index in order.tolist():
        im, label, sid, digest = data[index]
        high, low, region, box = crop_pair(im, sid, seed, model.size)
        side = high.shape[-1]
        changed = high.shape != low.shape
        masks = masks_for(label, region, data.ignore)
        truth = label[region]
        records.append(dict(sample_id=sid, data_sha256=digest, hw=list(label.shape),
                            yx=[s.start for s in region], side=side, low_hw=list(low.shape[-2:]),
                            degraded=changed, valid=int(masks["all"].sum())))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision=="bf16"):
            g = predict(model, im[None].to(device), text, side, box.to(device))
            h = predict(model, high.to(device), text, side)
            l = predict(model, low.to(device), text, side) if changed else h
        decoded = {}
        for stage in g:
            preds = {key: z.argmax(0) for key, z in (
                ("G", g[stage]), ("L", l[stage]), ("H", h[stage]),
                ("GL", g[stage]+l[stage]), ("GH", g[stage]+h[stage]))}
            decoded[stage] = preds["H"]
            if stage == "native":
                native_low = preds["L"]
            pairs = [("G", "H"), ("G", "GH")]
            if changed:
                pairs.extend([("G", "L"), ("L", "H"), ("GL", "GH")])
            for src, dst in pairs:
                name = f"{stage}/{src}_to_{dst}"
                for key, mask in masks.items():
                    if (name, key) not in table:
                        table[name, key] = Pair(data.classes)
                    table[name, key].add(preds[src], preds[dst], truth, mask)
        # Track whether the task head preserves correct native decisions on high-detail crops.
        for src, dst in (("native", "gated"), ("gated", "decoded")):
            if dst not in decoded:
                continue
            name = f"H/{src}_to_{dst}"
            for key, mask in masks.items():
                if (name, key) not in table:
                    table[name, key] = Pair(data.classes)
                table[name, key].add(decoded[src], decoded[dst], truth, mask)
        if changed and "decoded" in decoded:
            for key, mask in masks.items():
                counts = trace_recoveries(native_low, decoded["native"], decoded["gated"],
                                          decoded["decoded"], truth, mask)
                total = trace.setdefault(key, {})
                for name, value in counts.items():
                    total[name] = total.get(name, 0)+value
        del g, h, l
    if not any(r["valid"] for r in records):
        raise ValueError("No valid crop pixels")
    comparisons = {}
    for (name, key), pair in table.items():
        comparisons.setdefault(name, {})[key] = pair.result(seed)
    for key, row in trace.items():
        n = row["native_fixed"]
        assert n == comparisons["native/L_to_H"][key]["fixed"]
        row["decoded_retention"] = (row["retained_both"]+row["recovered_by_decoder"])/n if n else None
    return dict(native_recovery_trace=trace, scope="source validation crops only; not full-image or heldout results",
                precision=precision, seed=seed, classes=data.classes, requested=count, sampled=len(records),
                degraded_images=sum(r["degraded"] for r in records), samples=records,
                comparisons=comparisons)
