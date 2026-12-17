"""Training objectives, effective batch normalization, reproducible signal probes."""
import torch
import strategy
from base import legacy, K_ARMS, sample_ids
from nmodel import NModel
from monitor import branch_snapshot, measure, layer_norms
from ke_losses import Objective
from evidence import Evidence
from detail_metrics import MarginAudit, observe_pair, anchor_evidence


def build(a, device, arm, rank, size):
    enc = legacy.load_encoder(a.dinov3_repo, a.backbone, a.head, a.bpe, a.hashes, tune_qv=False)
    torch.manual_seed(a.seed)
    ts = getattr(a,"treatment","TS00")
    if ts in ("TS02","TS03") and arm in K_ARMS:
        model = strategy.Anchored(enc, "N00", size, rank)
    elif arm in K_ARMS:
        model = NModel(enc, "N00", size, rank)
    elif arm in legacy.ARMS:
        model = NModel(enc, arm, size, rank)
    else:
        model = Evidence(enc, arm, size, rank)
    return strategy.adapt(model,ts).to(device)


def optimize(model, batch, text, ignore, bank, a, opt, device, step):
    total = [int((batch[v+"_label"] != ignore).sum()) for v in ("global", "local")]
    nviews = sum(t > 0 for t in total)
    opt.zero_grad(set_to_none=True)
    if not nviews:
        return {"seg":0., "aux":0., "skipped":1}
    probe_step = step < 3 or (step+1)%a.probe_every == 0
    objective = Objective(model, a, ignore, total, probe_step, bank is not None)
    probe = objective.probe
    n = len(batch["ids"])
    queries = None
    if bank is not None:
        ids = sample_ids(len(bank), a.queries, a.seed, step)
        queries = bank.index_select(0, ids.to(device))
    stats = {"seg":0., "aux":0., "skipped":0}
    coverage = objective.coverage
    audit = None
    anchors = probe_step and objective.evidence and model.config.operator != "legacy"
    if anchors:
        stats["anchor_counts"] = {"global": {}, "local": {}}
    if probe_step and objective.evidence and model.config.detail and len(text) >= 2:
        audit = {"global": MarginAudit(), "local_fused": MarginAudit()}
    for start in range(0, n, a.microbatch_size):
        m = {k:v[start:start+a.microbatch_size].to(device) for k, v in batch.items()
             if isinstance(v, torch.Tensor)}
        fraction = len(m["box"])/n
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.precision == "bf16"):
            outputs = objective.forward(m, text)
        terms, details, parts = objective(outputs, m, queries, fraction)
        seg, aux = terms.segmentation, terms.auxiliary
        loss = seg+aux
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        stats["seg"] += float(seg.detach())
        stats["aux"] += float(aux.detach())
        if probe_step:
            for key, val in parts.items():
                stats[key] = stats.get(key, 0.) + float(val)
            for key, val in details.items():
                stats[key] = stats.get(key, 0.) + fraction*float(val.detach())
        if anchors:
            for view, state in zip(("global", "local"), outputs[2]):
                anchor_evidence(stats["anchor_counts"][view], state, m[view+"_label"], ignore)
        if audit:
            observe_pair(audit, model, outputs, m, text, ignore)
        del outputs, terms, parts, details, loss, seg, aux
    params = [p for p in model.parameters() if p.requires_grad]
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError(f"Disconnected: {missing}")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Backbone received gradients")
    if probe_step:
        stats["layer_grad_l2"] = layer_norms(model)
    if probe:
        stats["gradients"] = probe.finish()
        stats["query_ids"] = ids.tolist()
    if audit:
        stats["detail_audit"] = {view: meter.result() for view, meter in audit.items()}
    if coverage is not None:
        stats["coverage_counts"] = coverage
    snapshot = branch_snapshot(model) if objective.evidence and probe_step else None
    if snapshot:
        stats["branches"] = {}
        measure(snapshot, "preclip_l2", stats["branches"])
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    stats.update(preclip_norm=norm, clip_factor=min(1., 1./(norm+1e-6)))
    if snapshot:
        measure(snapshot, "postclip_l2", stats["branches"])
    tail = list(strategy.visual(model).values())
    if tail:
        stats["visual_postclip_l2"] = float(torch.stack([p.grad.norm() for p in tail]).norm())
        stats["visual_lr"] = opt.param_groups[1]["lr"]
    opt.step()
    if snapshot:
        measure(snapshot, "update_l2", stats["branches"])
    return stats
