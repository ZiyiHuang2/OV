"""Synthetic checks for area-weighted S2 supervision."""
import torch

from source_structure import patch_mass, structure_loss


def check():
    features = torch.tensor([[[[1., .8], [1., .8]], [[0., .6], [0., .6]]]], requires_grad=True)
    labels = torch.full((1, 32, 32), 255, dtype=torch.long)
    # An isolated patch has no supervised edge.
    labels[:, :16, :16] = 0
    assert structure_loss(features, labels, 2).item() == 0
    # A tiny object missed by centre sampling contributes an unlike-class pair.
    labels[0, 0, 16] = 1
    mass = patch_mass(labels, (2, 2), 2)
    assert mass[0, 1, 0, 1] == 1 / 256
    loss, counts = structure_loss(features, labels, 2, return_counts=True)
    assert counts == dict(same=0, different=1, active_different=1)
    torch.testing.assert_close(loss, torch.tensor(.5 * .3**2 / 256))
    loss.backward()
    assert features.grad[0, :, 0].norm() > 0 and features.grad[0, :, 1].norm() == 0
    # A mixed cell should retain both kinds of evidence. Class IDs carry no meaning.
    labels[0, 1, 16] = 0
    loss, counts = structure_loss(features, labels, 2, return_counts=True)
    assert counts == dict(same=1, different=1, active_different=1)
    swapped = torch.where(labels == 255, 255, 1 - labels)
    torch.testing.assert_close(loss, structure_loss(features, swapped, 2))
    print("S2 partial labels, tiny objects, mixed patches and gradients passed")


if __name__ == "__main__":
    check()
