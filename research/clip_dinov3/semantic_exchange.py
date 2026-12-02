"""Experimental local CLIP evidence retrieval, independent of vocabulary size.

This is not C3/C4 propagation: values are frozen native CLIP evidence, not
the task scores being propagated. The current task posterior is only a query.
Both passes reuse the same parameters and local DINO geometry.
"""
import torch
from torch import nn
from torch.nn import functional as F


EXCHANGE_MODES = ("adaptive", "matched_static", "matched_self", "matched_geometry")


class SemanticExchange(nn.Module):
    """Bounded residual toward retrieved native evidence on a 3x3 neighborhood.

    Inputs: seed/reference [B,N,K] in the SAME scaled-logit units,
    dino [B,N,D], text [K,T]. No labels, class IDs, or K-sized parameters.
    Zero gain is an exact identity; signed gain permits testing whether
    native evidence helps or hurts rather than assuming it must help.
    """
    def __init__(self, dino_dim, text_dim, width=32):
        super().__init__()
        self.geometry = nn.Linear(dino_dim, width, bias=False)
        self.words = nn.Linear(text_dim, width, bias=False)
        self.gate = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.gain = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _neighbors(grid, device):
        h, w = grid
        row, col = torch.meshgrid(torch.arange(h, device=device),
                                  torch.arange(w, device=device), indexing='ij')
        offsets = torch.arange(-1, 2, device=device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        y, x = row.flatten()[:, None] + dy.flatten(), col.flatten()[:, None] + dx.flatten()
        valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        return y.clamp(0, h-1)*w + x.clamp(0, w-1), valid

    def forward(self, seed, reference, dino, text, grid, steps=2, *, mode="adaptive", diagnostics=False):
        if steps not in (0, 1, 2):
            raise ValueError("Semantic exchange supports 0, 1 or 2 shared-weight passes")
        if mode not in EXCHANGE_MODES or (self.training and mode != "adaptive"):
            raise ValueError("Counterfactual exchange controls are evaluation only")
        if steps == 0 and mode != "adaptive":
            raise ValueError("Counterfactual evidence requires at least one pass")
        if steps == 0:
            return (seed, seed.new_zeros(seed.shape[:2])) if diagnostics else seed
        if seed.shape != reference.shape or seed.shape[:2] != dino.shape[:2] or seed.shape[-1] != len(text):
            raise ValueError("Semantic exchange input shapes differ")
        if seed.shape[1] != grid[0]*grid[1]:
            raise ValueError("Semantic exchange grid mismatch")
        # The bank is fixed native evidence; no gradient into either encoder.
        reference = reference.detach()
        idx, valid = self._neighbors(grid, seed.device)
        visual = F.normalize(self.geometry(dino.detach()).float(), dim=-1, eps=1e-6)
        words = F.normalize(self.words(text).float(), dim=-1, eps=1e-6)
        # [B,N,9], [B,N,9,K]; never allocate [B,N,N] or [B,N,K,D].
        geom = (visual[:, :, None, :] * visual[:, idx]).sum(-1)
        evidence = reference[:, idx]
        native_conf = reference.softmax(-1).amax(-1)
        current = seed
        # Counterfactual arms use the *same* per-patch signed step strengths
        # as the adaptive trajectory, not an independently recalibrated gate.
        # They are mechanism diagnostics, not separately trained models.
        counter = seed
        remaining = seed.new_ones(seed.shape[:2]) if diagnostics else None
        fixed_target = None
        if mode == "matched_geometry":
            geometry_weights = (geom / .2).masked_fill(~valid, -torch.inf).softmax(-1)
            fixed_target = (evidence * geometry_weights[..., None]).sum(-2)
        elif mode == "matched_self":
            fixed_target = reference
        for step in range(steps):
            posterior = current.softmax(-1)
            query = F.normalize(posterior @ words, dim=-1, eps=1e-6)
            semantic = (query[:, :, None, :] * query[:, idx]).sum(-1)
            weights = ((geom + semantic) / .2).masked_fill(~valid, -torch.inf).softmax(-1)
            retrieved = (evidence * weights[..., None]).sum(-2)
            coherence = (geom * weights).sum(-1)
            neighborhood_conf = (native_conf[:, idx] * weights).sum(-1)
            gate = self.gate(torch.stack((posterior.amax(-1), coherence, neighborhood_conf), -1)).sigmoid()
            # Each pass can move at most a quarter of the way toward the readout
            # (or away for negative learned gain). No claim of guaranteed novel recall.
            strength = .25*self.gain.tanh()*gate
            current = current + strength*(retrieved-current)
            if mode == "matched_static" and step == 0:
                fixed_target = retrieved
            if mode != "adaptive":
                counter = counter + strength*(fixed_target-counter)
            if diagnostics:
                remaining = remaining*(1-strength.squeeze(-1))
        value = current if mode == "adaptive" else counter
        return (value, 1-remaining) if diagnostics else value
