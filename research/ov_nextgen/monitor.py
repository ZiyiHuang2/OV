"""No changes to gradient flow, clipping, the loss, or AdamW state."""
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


def branch_snapshot(model):
    groups = {"semantic": [model.bias, *model.head["semantic"].parameters()]}
    if "space" in model.head:
        groups["space"] = list(model.head["space"].parameters())
    if "detail" in model.head:
        groups["detail"] = list(model.head["detail"].parameters())
    return {name: [(p, p.detach().clone()) for p in group] for name, group in groups.items()}


def measure(snapshot, key, dest):
    with torch.no_grad():
        for name, group in snapshot.items():
            values = [(p-before) if key == "update_l2" else p.grad for p, before in group]
            dest.setdefault(name, {})[key] = float(sum(v.square().sum() for v in values).sqrt())


def record_coverage(table, view, label, ignore, y, usable, informative=None):
    """Group exact eligible sites by 4-connected component area in input pixels."""
    cells = table.setdefault(view, {})
    y = y.reshape_as(usable)
    active = informative.cpu().numpy() if informative is not None else [None]*len(label)
    for source, target, accepted, signal in zip(label.cpu().numpy(), y.cpu().numpy(), usable.cpu().numpy(), active):
        for c in np.unique(source):
            if c == ignore:
                continue
            mask = source == c
            components, _ = ndimage.label(mask)
            areas = np.bincount(components.reshape(-1))
            scale = np.digitize(areas, [256, 1024])
            ids = F.interpolate(torch.from_numpy(components).float()[None, None],
                                size=target.shape, mode="nearest-exact")[0, 0].long().numpy()
            for j, name in enumerate(("lt256", "256to1023", "ge1024")):
                chosen = (target == c) & (scale[ids] == j)
                n = int(((areas[1:] > 0) & (scale[1:] == j)).sum())
                if n == 0:
                    continue
                row = cells.setdefault(str(int(c)), {}).setdefault(name,
                    dict(components=0, represented=0, sampled_sites=0, supervised_sites=0))
                row["components"] += n
                row["represented"] += int(len(np.unique(ids[chosen])))
                row["sampled_sites"] += int(chosen.sum())
                row["supervised_sites"] += int((accepted & chosen).sum())
                if signal is not None:
                    row["informative_sites"] = row.get("informative_sites", 0) + int((signal & chosen).sum())


@torch.no_grad()
def layer_norms(model):
    """Pre-clip L2, total loss. Keep one host synchronization for all groups."""
    head = model.head
    if isinstance(head, torch.nn.ModuleDict):
        adapter = head["semantic"]
        groups = {}
        if "space" in head:
            space = head["space"]
            groups["structure_1x1"] = space.structure
            if space.operator == "legacy":
                groups["kernel_3x3"] = space.mix
            else:
                groups.update({"spatial_"+k:m for k, m in space.mix.named_children()
                               if any(True for _ in m.parameters())})
        if "detail" in head:
            groups.update(detail_text=head["detail"].text, detail_pixels=head["detail"].encode)
    else:
        adapter = head.adapter
        g, l = head.interaction.to_text, head.interaction.to_visual
        groups = dict(global_query=g.q, global_out=g.up, local_query=l.qv, text_query=l.qt,
                      local_out=l.up, gate=head.anchor, decoder_out=head.decoder.out)
        groups.update({f"class_qk_{i}": stage.mix.qk for i, stage in enumerate(head.decoder.stages)})
    groups.update(adapter_in=adapter.projections, adapter_out=adapter.up[-1])
    values = torch.stack([sum(p.grad.square().sum() for p in m.parameters()).sqrt()
                          for m in groups.values()])
    return dict(zip(groups, values.cpu().tolist()))
