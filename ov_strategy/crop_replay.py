"""Replay the v1.3.1 D4 sampler on labels only. No model, GPU or image pixels needed."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F


def write_new(path, data):
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(payload+"\n")


def generator(key):
    digest = hashlib.sha256(key.encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))


def draws(h, w, sid, seed=42):
    """Return boxes in ORIGINAL coordinates with D4 transform parameters.
    Uniform uses exactly the draw order in multiview.train_collate.
    Strata uses a common random phase and a permuted cycle of five offsets.
    """
    side = max(1, min(512, min(h, w)//2))
    phase = torch.rand(2, generator=generator(f"phase:{seed}:{sid}"), dtype=torch.float64)
    order = torch.randperm(5, generator=generator(f"order:{seed}:{sid}")).tolist()
    for epoch in range(5):
        rng = generator(f"{seed}:{epoch}:{sid}")
        def rand(n):
            return int(torch.randint(n, (), generator=rng))
        turns, flip = rand(4), rand(2)
        height, width = (w, h) if turns%2 else (h, w)
        y, x = rand(height-side+1), rand(width-side+1)
        if flip:
            x = width-side-x
        y, x = ((y, x), (x, w-y-side), (h-y-side, w-x-side), (h-x-side, y))[turns]
        j = order[epoch]
        sy = int(((float(phase[0])+j/5)%1)*(h-side+1))
        sx = int(((float(phase[1])+2*j/5)%1)*(w-side+1))
        cy, cx = (y, x) if j == 4 else ((j//2)*(h-side), (j%2)*(w-side))
        yield turns, flip, side, dict(uniform=(y, x), strata=(sy, sx), corners=(cy, cx))


def d4(a, turns, flip):
    a = torch.rot90(a, turns, (-2, -1))
    return a.flip(-1) if flip else a


def resize(a, size=384):
    return F.interpolate(a[None, None].float(), (size, size), mode="nearest-exact")[0, 0].long()


def union_area(boxes):
    # Exact area of the union of half-open integer rectangles.
    xs = sorted({v for y, x, s in boxes for v in (x, x+s)})
    total = 0
    for a, b in zip(xs, xs[1:]):
        end = 0
        for y, x, s in sorted(boxes):
            if x <= a and x+s >= b:
                total += (b-a)*max(0, y+s-max(y, end))
                end = max(end, y+s)
    return total


def geometry(n=4096):
    out = {}
    for h, w in ((512, 512), (1024, 1024), (2048, 2048), (512, 1024)):
        stats = {}
        for i in range(n):
            steps = list(draws(h, w, f"geometry-{i}"))
            for name in steps[0][3]:
                boxes = [(*b[name], s) for _, _, s, b in steps]
                row = stats.setdefault(name, Counter())
                row["union"] += union_area(boxes)/(h*w)
                for tag, a, b in (("corner", h//20, w//20), ("center", h//2-5, w//2-5),
                                  ("quarter", h//4-5, w//4-5)):
                    row[tag+"_touch"] += any(y<a+10 and y+s>a and x<b+10 and x+s>b for y,x,s in boxes)
                    row[tag+"_full"] += any(y<=a and y+s>=a+10 and x<=b and x+s>=b+10 for y,x,s in boxes)
        out[f"{h}x{w}"] = {k:{name:v/n for name,v in row.items()} for k,row in stats.items()}
    return dict(scope="synthetic geometry only, 5 crops per ID, 10x10 box", ids_per_shape=n,
                seed=42, results=out)


def audit(path, sample_count):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    rows, ignore = spec["train"], int(spec["ignore_label"])
    names = json.loads((path.parent/spec["train_classes"]).read_text())
    if not names or len(set(names)) != len(names) or 0 <= ignore < len(names):
        raise ValueError("Bad vocabulary or ignore index")
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Empty train split or duplicate sample_id")
    order = torch.randperm(len(rows), generator=generator("source-audit-42"))[:sample_count].tolist()
    stats = {method:[Counter() for _ in names] for method in ("uniform", "strata", "corners")}
    digest = hashlib.sha256()
    shapes = Counter()
    for i in order:
        item = rows[i]
        sid = item["sample_id"]
        with Image.open(path.parent/item["sem_seg_file_name"]) as m:
            labels = np.array(m, dtype=np.int64)
        if labels.ndim != 2 or np.any((labels != ignore) & ((labels < 0) | (labels >= len(names)))):
            raise ValueError(f"Bad mask {sid}")
        digest.update(json.dumps([sid, labels.shape]).encode())
        digest.update(hashlib.sha256(labels.tobytes()).digest())
        h, w = labels.shape
        shapes[f"{h}x{w}"] += 1
        # Assign a unique ID to each 4-connected class component before cropping.
        ids = np.zeros_like(labels)
        owners = [-1]
        for c in np.unique(labels):
            if c == ignore:
                continue
            cc, num = ndimage.label(labels == c)
            where = cc > 0
            ids[where] = cc[where]+len(owners)-1
            owners.extend([int(c)]*num)
        area = np.bincount(ids.ravel(), minlength=len(owners))
        classes = torch.tensor(owners)
        grid = torch.from_numpy(ids)
        hits = {m: np.zeros(len(owners), dtype=int) for m in stats}
        pixels = {m: np.zeros(len(owners), dtype=int) for m in stats}
        whole = np.zeros(len(owners), dtype=int)
        for r, f, s, boxes in draws(h, w, sid):
            g = resize(d4(grid, r, f))
            whole += torch.bincount(g.flatten(), minlength=len(owners)).numpy()
            for method, (y,x) in boxes.items():
                crop = d4(grid[y:y+s, x:x+s], r, f)
                seen = torch.bincount(resize(crop).flatten(), minlength=len(owners)).numpy()
                hits[method] += seen > 0
                pixels[method] += seen
        for c in torch.unique(classes[1:]).tolist():
            cls = (classes == c).numpy()
            small = cls & (area < 256)
            missed_global = cls & (whole == 0)
            for method, by_class in stats.items():
                visits = hits[method]
                by_class[c].update(images=1, components=int(cls.sum()), small=int(small.sum()),
                   small_never_local=int((small & (visits==0)).sum()),
                   small_seen_once=int((small & (visits==1)).sum()),
                   never_global=int(missed_global.sum()), never_local=int((cls & (visits==0)).sum()),
                   never_either=int((missed_global & (visits==0)).sum()),
                   global_label_pixels=int(whole[cls].sum()), local_label_pixels=int(pixels[method][cls].sum()))
    for table in stats.values():
        for row in table:
            for num, den in [("small_never_local","small"), ("never_local","components"), ("never_either","components")]:
                row[num+"_rate"] = row[num]/row[den] if row[den] else None
    return dict(scope="source train masks only; D4 384; 5 epochs; no performance estimates",
                sampled=len(order), total=len(rows), seed=42, shapes=shapes, sampled_sha256=digest.hexdigest(),
                manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                results={method:dict(zip(names, table)) for method,table in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.samples < 1 or a.out.exists():
        parser.error("Choose a positive sample count and new output path")
    torch.set_num_threads(2)
    write_new(a.out, audit(a.source_manifest, a.samples) if a.source_manifest else geometry())
