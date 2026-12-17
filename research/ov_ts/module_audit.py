"""Synthetic design checks. No validation set, no performance measurement."""
import json
import torch
from torch import nn
from torch.nn import functional as F

from base import legacy
from evidence import Evidence, match_loss, neighborhood
from nmodel import NModel
from variants import ARMS, K_ARMS
from test_nseries import FakeEncoder


def parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def inventory(model):
    kinds = (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)
    counts = {kind.__name__:sum(parameters(m) for m in model.modules() if isinstance(m, kind))
              for kind in kinds}
    counts["other"] = parameters(model)-sum(counts.values())
    return dict(total=parameters(model), layers=counts,
                components={name:parameters(layer) for name, layer in model.head.named_children()})


def kernel_summary(name):
    torch.manual_seed(42)
    model = Evidence(FakeEncoder(), name, 64, 8)
    state = model.encode(torch.rand(1, 3, 64, 64)*255, torch.randn(5, 32))
    p = state["weights"][0, :, 5:9, 5:9]
    return dict(center_mean=float(p[4].mean()), entropy_mean_nats=float((-p*p.log()).sum(0).mean()))


def gradients():
    torch.manual_seed(42)
    m = NModel(FakeEncoder(), "N00", 64, 8)
    modules = dict(adapter_in=m.head.adapter.projections, adapter_out=m.head.adapter.up[-1],
                   global_q=m.head.interaction.to_text.q, global_out=m.head.interaction.to_text.up,
                   local_q=m.head.interaction.to_visual.qv, local_out=m.head.interaction.to_visual.up,
                   class_qk=m.head.decoder.stages[0].mix.qk, decoder_out=m.head.decoder.out)
    im, text = torch.rand(2, 3, 64, 64)*255, torch.randn(5, 32)
    y = torch.randint(5, (2, 64, 64))
    opt = torch.optim.AdamW(m.head.parameters(), lr=2e-4)
    norms = []
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        z = m.decode(m.encode(im, text), text, (64, 64))
        F.cross_entropy(z, y).backward()
        norms.append({k:float(sum(p.grad.square().sum() for p in layer.parameters()).sqrt())
                      for k, layer in modules.items()})
        opt.step()
    return norms


def spatial_control():
    logits = torch.zeros(1, 9, 8, 8, requires_grad=True)
    legal = F.interpolate(neighborhood(torch.ones(1, 1, 2, 2))[:, 0], scale_factor=4)
    w = logits.masked_fill(legal == 0, -torch.inf).softmax(1)
    y = torch.zeros((1, 32, 32), dtype=torch.long)
    rows = {}
    for name in ("all_same", "one_competitor"):
        mass = torch.tensor([[[1., 0.]]*4])
        if name == "one_competitor":
            mass[0, 1] = torch.tensor([0., 1.])
        counts = {}
        loss, cov = match_loss(w, mass, y, (2, 2), 255, .75, counts, "global")
        grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        rows[name] = dict(coverage=float(cov), grad_norm=float(grad.norm()),
                          **counts["global"]["0"]["ge1024"])
    return rows


def main():
    torch.manual_seed(42)
    models = {}
    for name in ARMS:
        enc = FakeEncoder(dim=1024)
        model = NModel(enc, "N00", 384, 64) if name in K_ARMS else Evidence(enc, name, 384, 64)
        models[name] = inventory(model)
    with torch.no_grad():
        kernels = {name:kernel_summary(name) for name in ("E01", "E01-G", "X0", "XL", "XQ", "XP", "XQ-R", "XQ-A")}
    result = dict(encoder="synthetic", trainable_inventory_dim1024_rank64=models,
        toy_gradient_l2_at_init_and_after_one_step=gradients(),
        toy_kernel_inner_4x4=kernels, toy_spatial=spatial_control())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
