"""Same-checkpoint, same-minibatch counterfactual K0 CE gradients. Never calls an optimizer."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from crop_replay import write_new


def use_repo(root):
    sys.path.insert(0, str(Path(root).resolve()/"research"/"ov_pilot"))
    import pilot
    pilot.audit.check()
    return pilot


def ce(z, y, ignore):
    return F.cross_entropy(z.float(), y, ignore_index=ignore, reduction="sum")


def losses(out, m, totals, ignore):
    from multiview import pull_global
    g, h, f = (out[name+"_logits"] for name in ("global", "local", "fused"))
    y = m["local_label"]
    v = sum(t > 0 for t in totals)
    if not v:
        raise ValueError("No valid labels")
    global_term = ce(g, m["global_label"], ignore)/(v*max(1, totals[0]))
    den = v*max(1, totals[1])
    local_term = ce(h, y, ignore)/den
    fused_term = ce(f, y, ignore)/den
    back = pull_global(g, m["box"], f.shape[-2:])
    projected = ce(back, y, ignore)/den
    return dict(T00=global_term+fused_term, T01=global_term+local_term,
                T02=global_term+.5*(fused_term+local_term),
                symmetric=global_term+.5*fused_term+.25*(projected+local_term))


def one_batch(model, batch, text, ignore, device, micro, bf16):
    """Per effective batch. Preserve train_collate inputs, logit geometry and valid counts."""
    totals = [int((batch[v+"_label"] != ignore).sum()) for v in ("global", "local")]
    if not all(totals):
        return {"skipped": True, "valid": totals}
    params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    group_sizes = {}
    for n, p in params:
        group_sizes.setdefault(n.split(".")[1], []).append(p.numel())
    grads, values = {}, {}
    correct = dict(global_only=0, local_only=0, both=0, neither=0, fused_correct=0,
                   fused_rescues_local=0, fused_breaks_local=0)
    from multiview import pull_global
    for start in range(0, len(batch["box"]), micro):
        m = {k: x[start:start+micro].to(device) for k,x in batch.items() if torch.is_tensor(x)}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            out = model(m["global_image"], m["local_image"], text, m["box"])
        terms = losses(out, m, totals, ignore)
        with torch.no_grad():
            y = m["local_label"]
            valid = y != ignore
            p = pull_global(out["global_logits"], m["box"], y.shape[-2:])
            a, b, c = [z.argmax(1) == y for z in (p, out["local_logits"], out["fused_logits"])]
            for k, mask in zip(correct, (a&~b, ~a&b, a&b, ~a&~b, c, c&~b, ~c&b)):
                correct[k] += int((mask & valid).sum())
        for i,(name, loss) in enumerate(terms.items()):
            values[name] = values.get(name, 0.)+float(loss.detach())
            g = torch.autograd.grad(loss, [p for _,p in params], retain_graph=i+1 < len(terms))
            vector = torch.cat([t.detach().flatten() for t in g]).float().cpu()
            if not bool(torch.isfinite(vector).all()) or not bool(torch.isfinite(loss)):
                raise FloatingPointError(name)
            if name in grads:
                grads[name].add_(vector)
            else:
                grads[name] = vector
            del g, vector
        del out, terms, loss
    groups = {"all":grads}
    start = 0
    names = [n.split(".")[1] for n, _ in params]
    for group, sizes in group_sizes.items():
        if names[start:start+len(sizes)] != [group]*len(sizes):
            raise ValueError("Parameter order changed")
        start += len(sizes)
    offset = 0
    for group, sizes in group_sizes.items():
        end = offset+sum(sizes)
        groups[group] = {n:t[offset:end] for n,t in grads.items()}
        offset = end
    result = {}
    for group, rows in groups.items():
        base = rows["T00"]
        norm = float(base.norm())
        stats = {}
        for arm, v in rows.items():
            size = float(v.norm())
            cosine = max(-1., min(1., float(v@base)/(norm*size))) if norm*size else None
            stats[arm] = dict(norm=size, cosine=cosine,
                              relative_delta=float((v-base).norm())/norm if norm else None)
        result[group] = stats
    identity = (grads["T02"]-.5*(grads["T00"]+grads["T01"])).norm()
    return dict(valid=totals, local_decision_counts=correct, ce=values, preclip=result,
                midpoint_relative_error=float(identity/grads["T00"].norm().clamp_min(1.e-10)),
                skipped=False)


def counterexample():
    # A correct or incorrect global prediction with the same indecisive local logits.
    results = []
    for margin in (-8., -4., 0., 4., 8.):
        a = torch.tensor([margin, 0.])
        h = torch.zeros(2, requires_grad=True)
        def nll(x):
            return -x.log_softmax(0)[0]
        f = .5*(a+h)
        terms = {"T00":.5*nll(f), "T01":.5*nll(h), "T02":.25*(nll(f)+nll(h)),
                 "symmetric":.25*nll(f)+.125*(nll(a)+nll(h))}
        results.append(dict(global_margin=margin, absolute_local_target_gradient={
            key:abs(float(torch.autograd.grad(v, h, retain_graph=True)[0][0])) for key,v in terms.items()}))
    return results


def colored_fixture(enc):
    """Match known colors to fake anchors. For testing disagreement counts only."""
    palette = torch.tensor([[.08,.08,.08], [.93,.17,.18], [.14,.94,.1],
                            [.13,.2,.98], [.88,.87,.18]])
    # FakeEncoder uses a fixed RGB projection plus a 0.45 offset on its last layer.
    text = F.normalize(palette @ enc.proj + .45, dim=-1)
    y, x = torch.meshgrid(torch.arange(128), torch.arange(160), indexing="ij")
    rows = []
    for i in range(3):
        label = ((x+8*i)//43+(y//47)*2)%5
        label[(x-2*y+20*i).abs()<9] = 4
        rgb = palette[label].permute(2,0,1)*255
        label[:8] = 255
        rows.append((rgb,label,f"color{i}",""))
    from multiview import train_collate
    return train_collate(rows, size=64, classes=5, ignore=255, seed=42, epoch=0), text


def run(a):
    pilot = use_repo(a.repo)
    legacy = pilot.legacy
    if a.synthetic:
        from test_next import MockTextEncoder, batch
        report = dict(scope="synthetic CPU, real N00 head, random weights before any training",
                      detail="5 queries, 3 samples, 64 pixels, ignore present, rank 8", runs=[])
        for seed in [11, 29, 47]:
            torch.manual_seed(seed)
            enc = MockTextEncoder()
            model = pilot.NModel(enc, "N00", 64, 8).eval()
            text = enc.text_features(["a","b","c","d","e"], legacy.PROMPTS)
            row = one_batch(model, batch(), text, 255, torch.device("cpu"), 1, False)
            report["runs"].append(dict(seed=seed, fixture="noise", **row))
            color, color_text = colored_fixture(enc)
            row = one_batch(model, color, color_text, 255, torch.device("cpu"), 1, False)
            report["runs"].append(dict(seed=seed, fixture="color", **row))
        report["two_class_example"] = counterexample()
        return report

    env = os.environ
    check = pilot.inspect(env)
    if not check["ok"]:
        raise ValueError(check["errors"])
    device = torch.device("cuda")
    legacy.seed_everything(42)
    state = torch.load(a.n00, map_location="cpu", weights_only=True)
    meta = pilot.verify(state, check["source"], env["SOURCE_NAME"], check["weights"])
    if (meta["arm"] != "N00" or meta["schema"] != legacy.SCHEMA or meta["size"] != 384
            or meta["fraction"] != .5 or meta["window"] != 512 or meta["augment"] != "d4"
            or meta["batch_size"] != 8 or meta["seed"] != 42):
        raise ValueError("Expected historical N00 D4, 384px, batch 8, seed 42")
    enc = legacy.load_encoder(*[env[k] for k in ("DINOV3_REPO","BACKBONE","HEAD","BPE")],
                              check["weights"], tune_qv=False)
    model = pilot.NModel(enc, "N00", 384, meta["rank"])
    model.restore(state["model"])
    model.to(device).eval()
    data = legacy.ManifestData(env["SOURCE_MANIFEST"], "train")
    text = enc.text_features(data.classes, legacy.PROMPTS).detach()
    report = dict(scope="source train gradients at fixed N00 best; eval mode, no updates",
                  checkpoint_sha256=legacy.sha256_file(a.n00), source_manifest=data.manifest_sha256,
                  microbatch=a.micro, precision=meta["precision"], recipe_seed=42,
                  script_sha256=legacy.sha256_file(__file__), runs=[])
    # First n effective batches of each historical epoch, replayed at the same fixed weights.
    for epoch in range(5):
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(42+epoch))
        for i in range(a.batches):
            ids = order[8*i:8*i+8].tolist()
            if len(ids) != 8:
                raise ValueError("Requested too many batches")
            batch_data = legacy.train_collate([data[j] for j in ids], size=384, classes=len(text),
                          ignore=data.ignore, seed=42, epoch=epoch, augment="d4")
            row = one_batch(model, batch_data, text, data.ignore, device, a.micro, meta["precision"]=="bf16")
            report["runs"].append(dict(epoch=epoch+1, batch=i+1, row_indices=ids, **row))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--n00", type=Path)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--micro", type=int, default=1, choices=(1,2,4))
    args = p.parse_args()
    if args.out.exists() or args.batches < 1:
        p.error("Provide a new output file and positive number of batches per epoch")
    write_new(args.out, run(args))
