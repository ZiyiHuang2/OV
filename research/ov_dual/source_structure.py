"""S2 local affinity supervision on adapted features before class matching."""
import torch
import torch.nn.functional as F


def backward_remote(loss, adapter, *, adapter_only):
    """After COCO backward, accumulate a separate RS graph without clearing existing grads."""
    if adapter_only:
        loss.backward(inputs=tuple(p for p in adapter.parameters() if p.requires_grad))
    else:
        loss.backward()


def patch_mass(labels, grid, classes):
    """BKH'W' area fractions. Ignored pixels contribute to no class."""
    b, h, w = labels.shape
    gh, gw = grid
    cells = labels.reshape(b, gh, h//gh, gw, w//gw).transpose(2, 3).flatten(3)
    counts = labels.new_zeros((b, gh, gw, classes + 1), dtype=torch.float32)
    counts.scatter_add_(-1, cells.masked_fill(cells == 255, classes), torch.ones_like(cells, dtype=counts.dtype))
    return counts[..., :classes].movedim(-1, 1) / cells.shape[-1]


def structure_loss(features, labels, classes, *, return_counts=False):
    """Each edge can carry both positive and negative pixel pairs."""
    z = F.normalize(features.float(), dim=1)
    y = patch_mass(labels, z.shape[-2:], classes)
    # The geometric mean of the two endpoints' inverse-sqrt area weights.
    y = y * y.sum((0, 2, 3), keepdim=True).clamp_min(1).pow(-.25)
    edges = []
    for dim in (-1, -2):
        left, right = y.transpose(dim, -1).unfold(-1, 2, 1).unbind(-1)
        a, b = z.transpose(dim, -1).unfold(-1, 2, 1).unbind(-1)
        sim = (a * b).sum(1)
        same = (left * right).sum(1)
        different = (left * (right.sum(1, keepdim=True) - right)).sum(1)
        edges.append(torch.stack([sim, same, different]).flatten(1))
    sim, same, different = torch.cat(edges, dim=1)
    # A handful of annotated pixels should not carry the weight of a full pair.
    pos = (same * (1 - sim).square()).sum() / same.sum().clamp_min(1)
    neg = (different * F.relu(sim - .5).square()).sum() / different.sum().clamp_min(1)
    loss = .5 * (pos + neg)
    if return_counts:
        return loss, {"same": (same > 0).sum().item(), "different": (different > 0).sum().item(),
                      "active_different": ((different > 0) & (sim > .5)).sum().item()}
    return loss
