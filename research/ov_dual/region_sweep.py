"""Paired R0/R1 whole-image and test-time augmentation evaluation, without training."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from run_dual import ms
from compare_matrix import DOMAINS
from region_model import RegionModel, clip_prefix, region_delta, cosine, map_grid

RECIPES = tuple(view + suffix for view in ("whole", "rot", "tiles", "blend", "multi")
                for suffix in ("", "_desc"))
PILOT = 24


def sample_ids(data):
    def key(s):
        return hashlib.sha256(("region-42/" + s).encode()).digest()
    return set(sorted((r["sample_id"] for r in data.rows), key=key)[:PILOT])


def banks(model, names, phrases, recipes):
    result = {}
    for desc in sorted({r.endswith("_desc") for r in recipes}):
        additions = phrases if desc else None
        t, tokens, _ = ms.build_text_bank(model.encoder, names, ms.PROMPTS, additions,
                                          require_descriptions=desc)
        tower = model.clip_tower
        if desc:
            import clip
            t = F.normalize(tokens.mean(1), dim=-1)
            sentences = [s for c in names for s in [p.format(c) for p in ms.PROMPTS] + phrases[c]]
            ids = clip.tokenize(sentences).to(t.device)
            z = F.normalize(tower.clip.encode_text(ids).float(), dim=-1)
            u = F.normalize(z.reshape(len(names), -1, z.shape[-1]).mean(1), dim=-1)
        else:
            u = tower.text_features(names, ms.PROMPTS)
        result[desc] = (t, u)
    return result


def read(model, x, texts):
    raw, _, grid = model.encoder(x, model.size)
    prefix = clip_prefix(model.clip_tower, x)
    for desc, (t, u) in texts.items():
        z = model.encoder.scale * cosine(raw, t).float()
        change = region_delta(model.clip_tower, prefix, z.softmax(-1), u)
        yield desc, torch.stack((map_grid(z, grid), map_grid(z + change, grid)))


def resize(x, size):
    return F.interpolate(x.flatten(0, 1), size, mode="bilinear",
                         align_corners=False).unflatten(0, x.shape[:2])


def predict(model, images, texts, recipes):
    views = {r.split("_")[0] for r in recipes}
    whole, rotated, local = {}, {}, {}
    if views != {"tiles"}:
        for k in range(4 if views & {"rot", "multi"} else 1):
            x = torch.rot90(images, k, (-2, -1)) if k else images
            for desc, scores in read(model, x, texts):
                if not k:
                    whole[desc] = scores
                    rotated[desc] = scores
                else:
                    rotated[desc] = rotated[desc] + torch.rot90(scores, -k, (-2, -1))
    if views & {"tiles", "blend", "multi"}:
        # Four overlapping crops cover the frame. 60% of each axis maps to 384/640.
        h, w = images.shape[-2:]
        ch, cw = round(.6*h), round(.6*w)
        count = torch.zeros((640, 640), device=images.device)
        for y in (0, 1):
            for x in (0, 1):
                sy, sx = y*(h-ch), x*(w-cw)
                box = (slice(256*y, 256*y+384), slice(256*x, 256*x+384))
                count[box] += 1
                for desc, scores in read(model, images[..., sy:sy+ch, sx:sx+cw], texts):
                    if desc not in local:
                        local[desc] = scores.new_zeros((*scores.shape[:3], 640, 640))
                    local[desc][..., box[0], box[1]] += resize(scores, 384)
        for scores in local.values():
            scores.div_(count)
    for name in recipes:
        desc = name.endswith("_desc")
        view = name.split("_")[0]
        if view == "tiles":
            z = local[desc]
        else:
            z = rotated[desc] / 4 if view in ("rot", "multi") else whole[desc]
            if view in ("blend", "multi"):
                z = (resize(z, 640) + local[desc]) / 2
        if not torch.isfinite(z).all():
            raise RuntimeError(name)
        yield name, z


def evaluate(model, root, domain, recipes, pilot, phrases, out):
    data = ms.ManifestData(root/"data"/domain/"manifest.json", "val", hash_rows=True)
    ids = sample_ids(data)
    if pilot:
        data.rows = [row for row in data.rows if row["sample_id"] in ids]
    k = len(data.classes)
    totals = {name: torch.zeros(2, 2, k, k, device="cuda", dtype=torch.long) for name in recipes}
    text = banks(model, data.classes, phrases, recipes)
    digest = hashlib.sha256()
    order = hashlib.sha256()
    batch = 8 if domain in {"potsdam", "dlrsd", "vaihingen", "whdld"} else 1
    loader = torch.utils.data.DataLoader(data, batch_size=batch, num_workers=2)
    torch.cuda.synchronize()
    start = time.monotonic()
    for step, (images, labels, names, hashes) in enumerate(loader):
        for sid, sha in zip(names, hashes):
            order.update((sid+"\n").encode())
            digest.update(bytes.fromhex(sha))
        group = torch.tensor([int(s in ids) for s in names], device="cuda")[:, None, None]
        y = labels.cuda()
        valid = y != data.ignore
        offset = (group*k + y)[valid] * k
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = images.cuda()
            if pilot and not step:
                ref = model(x, text[False])
                check = torch.stack([ref["native_logits"], ref["coarse_logits"]])
                del ref
            for name, scores in predict(model, x, text, recipes):
                if pilot and not step and name == "whole":
                    torch.testing.assert_close(scores, check, rtol=0, atol=0)
                for i, logits in enumerate(scores):
                    pred = F.interpolate(logits, y.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
                    counts = torch.bincount(offset + pred[valid], minlength=2*k*k)
                    totals[name][i] += counts.reshape(2, k, k)
        if step and step % 500 == 0:
            print(domain, step, len(loader), flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if not pilot:
        pilot_row = json.loads((root/"runs/region_sweep/pilot"/(domain+".json")).read_text())
        assert sorted(ids) == pilot_row["pilot_ids"] and pilot_row["code"] == ms.sha256_file(Path(__file__))
        baseline = json.loads((root/"runs/paired_eval/R0/native"/domain/"report.json").read_text())
        assert digest.hexdigest() == baseline["target_data_sha256"]
        assert order.hexdigest() == baseline["ordered_ids_sha256"]
        assert data.classes == baseline["eval_classes"] and len(data) == baseline["images"]
    results = {}
    for name, pair in totals.items():
        results[name] = {}
        for i, (other, selected) in enumerate(pair.cpu()):
            row = {"all": ms.metrics(other+selected, data.classes),
                   "pilot": ms.metrics(selected, data.classes)}
            if not pilot:
                row["remaining"] = ms.metrics(other, data.classes)
            results[name]["R"+str(i)] = row
    ms.report(out, dict(dataset=domain, images=len(data), pilot_ids=sorted(ids),
                        batch=batch, seconds=elapsed, ordered_ids_sha256=order.hexdigest(),
                        target_data_sha256=digest.hexdigest(), manifest=data.manifest_sha256,
                        code=ms.sha256_file(Path(__file__)), results=results))
    print(domain, len(data), round(elapsed, 2), flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("pilot", *RECIPES))
    p.add_argument("--domains", nargs="+", choices=DOMAINS, default=DOMAINS)
    args = p.parse_args()
    pilot = args.mode == "pilot"
    recipes = RECIPES if pilot else (args.mode,)
    root = Path.cwd()
    out = root/"runs/region_sweep"/args.mode
    out.mkdir(exist_ok=True, parents=True)
    ms.seed_everything(42)
    cfg = json.loads((root/"q/weights.json").read_text())
    keys = ("backbone","head","bpe")
    encoder = ms.load_encoder(root/"dinov3", *(root/"weights"/cfg[k+"_file"] for k in keys),
                              {k:cfg[k+"_sha256"] for k in keys})
    model = RegionModel(encoder, root/"weights/cseries/ViT-B-16.pt", 384, "R1").eval().cuda()
    path = root/"data/descriptions/m06_bank_grouped42.json"
    assert ms.sha256_file(path) == "93ca634b5cceac8b3bf401fee18b295304b66398e4e35f3dd1ad2d4b2a74085b"
    phrases = json.loads(path.read_text())
    for d in args.domains:
        dest = out/(d+".json")
        if dest.exists():
            raise FileExistsError(dest)
        evaluate(model, root, d, recipes, pilot, phrases, dest)


if __name__ == "__main__":
    main()
