"""Offline dependency check and optional G-family/source-vocab feasibility audit."""
import argparse
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check():
    spec = json.loads((ROOT/"upstream.json").read_text())
    changed = []
    for name, digest in spec["files"].items():
        path = ROOT.parent/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(name)
    unexpected = [p.name for p in (ROOT.parent/"ov_transfer_multiview").glob("*.py")
                  if not p.name.startswith("test_") and str(p.relative_to(ROOT.parent)) not in spec["files"]]
    if changed or unexpected:
        raise ValueError(f"Check upstream {spec['commit']}, changed/missing={changed}, unexpected={unexpected}")
    return spec["commit"]


def counts(data, families):
    import torch
    from base import unique
    unique(data.classes)
    names = [name for group in families.values() for name in group]
    unique(names)
    if any(len(group) < 2 for group in families.values()) or not set(names) <= set(data.classes):
        raise ValueError("Supply disjoint source families with at least two named children")
    result = {}
    pixels = torch.zeros(len(data.classes), dtype=torch.long)
    images = torch.zeros_like(pixels)
    for _, mask, _, _ in data:
        hist = torch.bincount(mask[mask != data.ignore], minlength=len(data.classes))
        pixels += hist
        images += hist > 0
    for parent, children in families.items():
        result[parent] = {name: dict(pixels=int(pixels[data.classes.index(name)]),
                                    images=int(images[data.classes.index(name)])) for name in children}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", type=Path)
    p.add_argument("--families", type=Path)
    p.add_argument("--vocab", type=Path)
    p.add_argument("--parent-vocab", type=Path)
    p.add_argument("--arm", choices=("K2", "K3"), default="K2")
    p.add_argument("--queries", type=int, default=16)
    a = p.parse_args()
    if a.parent_vocab and not a.vocab:
        p.error("--parent-vocab requires --vocab")
    report = {"base": check()}
    if a.source_manifest:
        from base import bank, legacy, read
        source = legacy.source_identity(a.source_manifest)
        report.update(source=source)
        if a.vocab:
            report["vocabulary"] = bank(a.arm, source["classes"], a.vocab, a.queries, a.parent_vocab)
        if a.families:
            report["families"] = counts(legacy.ManifestData(a.source_manifest, "train"), read(a.families))
    elif a.families or a.vocab:
        p.error("Provide --source-manifest for data audit")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
