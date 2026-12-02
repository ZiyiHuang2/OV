"""Experimental local CLIP evidence retrieval, independent of vocabulary size.

This is not C3/C4 propagation: values are frozen native CLIP evidence, not
the task scores being propagated. The current task posterior is only a query.
Both passes reuse the same parameters and local DINO geometry.
"""
import torch
from torch import nn
from torch.nn import functional as F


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

    def forward(self, seed, reference, dino, text, grid, steps=2):
        if steps not in (0, 1, 2):
            raise ValueError("Semantic exchange supports 0, 1 or 2 shared-weight passes")
        if steps == 0:
            return seed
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
        for _ in range(steps):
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
            current = current + .25*self.gain.tanh()*gate*(retrieved-current)
        return current
