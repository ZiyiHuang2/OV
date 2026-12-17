"""K arms use the unmodified N00 model. KD is computed before EvidenceGate."""
import torch
import torch.nn.functional as F
from core import cosine
from multiview import pull_global


def paired(model, batch, text):
    # encode() returns frozen layers and the live adapter output.
    # Do not run the backbone again for the auxiliary vocabulary.
    g = model.encode(batch["global_image"], text)
    l = model.encode(batch["local_image"], text)
    gl = model.decode(g, text, batch["global_image"].shape[-2:])
    ll = model.decode(l, text, batch["local_image"].shape[-2:])
    l["local_logits"] = ll
    return gl, .5 * (ll + pull_global(gl, batch["box"], ll.shape[-2:])), (g, l)


def response(head, state, queries, semantic_only=False):
    with torch.autocast(device_type=queries.device.type, enabled=False):
        text = queries.detach().float()
        with torch.no_grad():
            teacher = cosine(state.get("teacher",state["layers"][-1]).float(), text)
        if semantic_only:
            return cosine(state["base"].float(), text), teacher
        student, _ = head.interaction(state["base"].float(), text, state["grid"])
        return student, teacher


def distill(head, states, queries, delta, semantic_only=False):
    students, teachers = zip(*(response(head, s, queries, semantic_only) for s in states))
    s, t = torch.cat(students), torch.cat(teachers)
    loss = F.huber_loss(s, t, delta=delta)
    with torch.no_grad():
        stats = {"abs_error": (s-t).abs().mean(), "teacher_rms": t.square().mean().sqrt(),
                 "student_rms": s.square().mean().sqrt(),
                 "teacher_peak": t.amax(1).mean(), "outside_delta": ((s-t).abs() > delta).float().mean()}
    return loss, stats


class GradProbe:
    """Collect full effective-batch gradients, BEFORE global norm clipping."""
    def __init__(self, head, semantic_only=False):
        groups = {"semantic": head["semantic"]} if semantic_only else {
            "adapter": head.adapter, "interaction": head.interaction}
        self.params = []
        self.slices = {}
        for name, module in groups.items():
            start = len(self.params)
            self.params.extend(module.parameters())
            self.slices[name] = slice(start, len(self.params))
        self.grad = [None, None]

    def add(self, seg, weighted_kd):
        for i, loss in enumerate((seg, weighted_kd)):
            gs = torch.autograd.grad(loss, self.params, retain_graph=True)
            if self.grad[i] is None:
                self.grad[i] = list(gs)
            else:
                for buf, v in zip(self.grad[i], gs):
                    buf.add_(v)

    def finish(self):
        result = {}
        for name, sl in self.slices.items():
            u, v = [torch.cat([p.flatten() for p in group[sl]]) for group in self.grad]
            a, b = float(u.norm()), float(v.norm())
            result[name] = {"seg_norm": a, "weighted_kd_norm": b,
                            "ratio": b/a if a else None,
                            "cosine": float(torch.dot(u, v)/(a*b)) if a*b else None}
        return result
