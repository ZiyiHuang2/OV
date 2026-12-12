"""Paired frozen inference on explicit validation samples. No optimization."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from grid_phase import GridPhaseA04, SIZE
from next_model import NextModel
from text_bank import PROMPTS, build_text_bank
from data import ManifestData
from encoder import load_encoder, sha256_file
from inference import metrics
from run_mseries import code_hashes
from run_transfer import seed_everything


def verify_sources(saved, current):
    if saved == current:
        return []
    # The training tree also registered A00/A03. Only this audited pair is allowed.
    old = "9e5abac1aef8a6c861725eb119ac8f26db8b317707b875e8e62e4e063e4f54b4"
    new = "d76408d4a3d624d2c334a1c69913c6b1ad87a076d2649dd46876aecfed9fb505"
    if saved["next"]["next_core.py"] == old and current["next"]["next_core.py"] == new:
        if {**saved, "next": {**saved["next"], "next_core.py": new}} == current:
            return ["next_core.py"]
    raise ValueError("Unreviewed M-series source difference. Use the pinned checkout with LF endings.")


def load_pair(args):
    states = []
    provenance = {}
    current = code_hashes()
    for path, source in [(args.grouped, "GlobalRSOV95K-grouped42"), (args.coco, "COCO-Stuff41")]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["meta"]
        expected = dict(schema="mseries-v2-2", arm="A04-P10", size=SIZE, tune="frozen", upsampler="guided",
                        decode_resolution="grid4", prompts=list(PROMPTS), descriptions_sha256=None)
        if (state["kind"] != "eval" or meta["source"]["name"] != source or
                any(meta[k] != v for k, v in expected.items())):
            raise ValueError(f"Expected frozen A04-P10 evaluation checkpoint for {source}")
        changes = verify_sources(meta["code"], current)
        provenance[source] = dict(sha256=sha256_file(path), step=state["step"],
                                  augment=meta["augment"], differing_sources=changes)
        states.append(state)
    hashes = states[0]["meta"]["weights"]
    if hashes != states[1]["meta"]["weights"]:
        raise ValueError("Encoder weights differ")
    enc = load_encoder(args.dinov3, args.backbone, args.head, args.bpe, hashes)
    models = []
    for state in states:
        model = NextModel(enc, "A04-P10", rank=state["meta"]["rank"])
        model.restore(state["model"])
        models.append(model)
    return GridPhaseA04(*models).to(args.device), provenance


def regions(gt, ignore):
    """Native GT masks. Exclude ignore transitions when locating boundaries."""
    valid = gt != ignore
    y, x = [(np.arange(n) + .5) * SIZE / n for n in gt.shape]
    center = valid & ((32 <= y) & (y < SIZE-32))[:, None] & ((32 <= x) & (x < SIZE-32))
    edge = np.zeros_like(valid)
    for axis in (0, 1):
        a, b = [np.swapaxes(t, 0, axis) for t in (gt, valid)]
        diff = b[:-1] & b[1:] & (a[:-1] != a[1:])
        e = edge.swapaxes(0, axis)
        e[:-1] |= diff
        e[1:] |= diff
    kernel = tuple(2*round(n*4/SIZE)+1 for n in gt.shape)
    return {"full": valid, "center": center, "edge": center & maximum_filter(edge, size=kernel)}


@torch.inference_mode()
def evaluate(net, spec, directory, device, pairs_only):
    data = ManifestData(spec["manifest"], "val", hash_rows=True)
    indices = {r["sample_id"]: i for i, r in enumerate(data.rows)}
    ids = spec["ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= indices.keys():
        raise ValueError("Select unique, known val IDs")
    bank = build_text_bank(net.encoder, data.classes)
    n = len(data.classes)
    rows, digests, fixes = [], [], []
    for sid in ids:
        image, mask, _, digest = data[indices[sid]]
        digests.append(digest)
        gt = mask.numpy()
        zones = regions(gt, data.ignore)
        row = {}
        edge = zones["edge"]
        correct = {}
        for name, logits in net.readouts(image[None].to(device), bank, pairs_only=pairs_only):
            pred = logits[0].max(0).indices.cpu().numpy()
            if name.startswith(("base_", "local_")):
                correct[name] = pred[edge] == gt[edge]
            bins = gt*n + pred
            for zone, selected in zones.items():
                # A shifted view alone has no prediction at the lost right/bottom strip.
                if zone == "full" and name not in ("base_0", "local_0") and not name.startswith(("mean_", "pair_")):
                    continue
                row[f"{zone}/{name}"] = np.bincount(bins[selected], minlength=n*n).reshape(n, n)
        rows.append(row)
        # Store enough counts to compare the same corrected locations at each origin.
        fixed = {k[5:]: ~v & correct["local_" + k[5:]] for k, v in correct.items()
                 if k.startswith("base_")}
        fixes.append({s: [int(f.sum()), int((f & fixed["0"]).sum())] for s, f in fixed.items()})
        print(directory.name, len(rows), "/", len(ids), flush=True)

    counts = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    directory.mkdir()
    np.savez_compressed(directory / "counts.npz", ids=ids, digests=digests, classes=data.classes, **counts)
    scores = {k: metrics(torch.from_numpy(v.sum(0)), data.classes)["miou_percent"]
              for k, v in counts.items()}
    report = dict(samples=len(ids), manifest_sha256=data.manifest_sha256,
                  vocab_sha256=data.vocab_sha256, miou_percent=scores, edge_fixes=fixes)
    (directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dinov3", "backbone", "head", "bpe", "grouped", "coco", "datasets", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pairs-only", action="store_true", help="Run 0/8/16 without the guide intervention")
    args = p.parse_args()
    specs = json.loads(args.datasets.read_text())
    if not specs or any(not k.isidentifier() for k in specs):
        p.error("Use nonempty dataset keys such as loveda")
    seed_everything(42)
    net, provenance = load_pair(args)
    args.output.mkdir(parents=True)
    run = dict(checkpoints=provenance, torch=torch.__version__, device=args.device, pairs_only=args.pairs_only,
               datasets_sha256=sha256_file(args.datasets),
               scripts={f: sha256_file(Path(__file__).with_name(f)) for f in ("grid_phase.py", "run_phase.py")})
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    for key, spec in specs.items():
        evaluate(net, spec, args.output / key, args.device, args.pairs_only)


if __name__ == "__main__":
    main()
