"""Paired no-detail decisions, measured on the same post-resize logit grid."""
import torch

from multiview import pull_global

# Single class bound after centering 16 tanh values, then two classes.
PAIR_BOUND = 4 * (1 - 1/16)
BINS = ("tie", "(0,0.5]", "(0.5,1]", "(1,2]", "(2,3.75]", ">3.75")
FIELDS = ("valid", "before_right", "fixed", "broken", "wrong_to_other_wrong",
          "margin_sum", "max_abs_delta_sum", "delta_span_sum", "span_reaches_margin",
          "wrong_gt_gap_gt_bound")


class MarginAudit:
    """Bound on potential flips vs. observed flips. Sum counts across microbatches."""
    def __init__(self):
        self.counts = torch.zeros(len(BINS), len(FIELDS), dtype=torch.float64)

    @torch.no_grad()
    def add(self, before, after, labels, ignore):
        if (before.ndim != 4 or before.shape != after.shape or before.shape[1] < 2
                or labels.shape != before[:, 0].shape):
            raise ValueError("Expected paired B,K,H,W logits with K>=2 and B,H,W labels")
        # Bound memory for large images. Do not materialize a third full K,H,W tensor.
        partial = self.counts.to(before.device).new_zeros(self.counts.shape)
        for a, b, y in zip(before.split(128, 2), after.split(128, 2), labels.split(128, 1)):
            a, b = a.float(), b.float()
            valid = y != ignore
            best, runner = a.topk(2, dim=1).values.unbind(1)
            margin = best-runner
            old, new = a.argmax(1), b.argmax(1)
            right, correct = old == y, new == y
            truth = a.gather(1, y.masked_fill(~valid, 0)[:, None])[:, 0]
            lo, hi = torch.aminmax(b-a, dim=1)
            span = hi-lo
            bucket = torch.bucketize(margin, margin.new_tensor([0., .5, 1., 2., PAIR_BOUND]))
            cols = (valid, right, ~right & correct, right & ~correct,
                    ~right & ~correct & (old != new), margin, torch.maximum(-lo, hi),
                    span, (span >= margin) & (margin > 0), (best-truth) > PAIR_BOUND)
            # Route ignored sites into a disposable bin.
            ids = bucket.masked_fill(~valid, len(BINS)).flatten()
            sums = torch.stack([torch.bincount(ids, weights=c.flatten().double(),
                                               minlength=len(BINS)+1)[:-1] for c in cols], dim=1)
            partial += sums
        if not torch.isfinite(partial).all():
            raise FloatingPointError("Non-finite detail audit")
        self.counts += partial.cpu()

    def result(self):
        def describe(row):
            s = {k: v if k.endswith("_sum") else int(v) for k, v in zip(FIELDS, row.tolist())}
            n = s["valid"]
            s["net_correct"] = s["fixed"]-s["broken"]
            s["net_accuracy_pp"] = 100*s["net_correct"]/n if n else None
            s["mean_max_abs_delta"] = s["max_abs_delta_sum"]/n if n else None
            s["mean_margin"] = s["margin_sum"]/n if n else None
            s["span_over_margin_sums"] = s["delta_span_sum"]/s["margin_sum"] if s["margin_sum"] else None
            return s
        return dict(total=describe(self.counts.sum(0)),
                    by_margin={k: describe(row) for k, row in zip(BINS, self.counts)})


@torch.no_grad()
def observe_pair(audits, model, outputs, batch, text, ignore):
    """Reuse encoder states and identical kernels. No new stochastic operations."""
    gl, fused, states = outputs
    def without_detail(s):
        return model.decode(dict(s, detail=torch.zeros_like(s["detail"])), text, gl.shape[-2:])
    base = without_detail(states[0])
    audits["global"].add(base, gl, batch["global_label"], ignore)
    projected = pull_global(base, batch["box"], fused.shape[-2:])
    del base
    local = .5*(without_detail(states[1])+projected)
    audits["local_fused"].add(local, fused, batch["local_label"], ignore)


@torch.no_grad()
def anchor_evidence(counts, state, label, ignore):
    """One view before final resize. A fixed competitor can certify impossibility.
    Not finding one does not certify that a correct convex mixture exists.
    """
    import torch.nn.functional as F
    scores = state["score"].float()
    b, sites, k = scores.shape
    h, w = state["grid"]
    y = F.interpolate(label[:, None].float(), (4*h, 4*w), mode="nearest-exact")[:, 0].long()
    y = y.reshape(b, h, 4, w, 4).permute(0, 1, 3, 2, 4).reshape(b, sites, 16)
    # Scores [batch, cell, class, neighbor]. Use only legal offsets on borders.
    z = scores.transpose(1, 2).reshape(b, k, h, w)
    local = F.unfold(z, 3, padding=1).view(b, k, 9, sites).permute(0, 3, 1, 2)
    legal = F.unfold(z.new_ones(1, 1, h, w), 3, padding=1).transpose(1, 2).bool()
    valid = y != ignore
    ids = y.masked_fill(~valid, 0)
    gt = local.gather(2, ids[..., None].expand(-1, -1, -1, 9))
    witness = ((gt == local.amax(2, keepdim=True)) & legal[:, :, None]).any(-1)
    # Avoid allocating a full [batch, cell, 16, K, 9] block for large vocabularies.
    dominance = torch.zeros_like(gt[..., 0])
    for chunk in local.split(8, dim=2):
        diff = chunk[:, :, None]-gt[..., None, :]
        diff.masked_fill_(~legal[:, :, None, None], torch.inf)
        dominance = torch.maximum(dominance, diff.amin(-1).amax(-1))
    stats = (valid, witness & valid, (dominance > 0) & valid, (dominance > PAIR_BOUND) & valid)
    totals = torch.stack([torch.bincount(ids[s], minlength=k) for s in stats], dim=1).tolist()
    for c, row in enumerate(totals):
        if row[0]:
            dest = counts.setdefault(str(c), {})
            for key, n in zip(("sites", "top1_or_tie", "dominated", "dominated_gt_3_75"), row):
                dest[key] = dest.get(key, 0)+n
