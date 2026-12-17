"""Loss composition for a paired forward pass. Denominators span the effective batch."""
from dataclasses import dataclass
from functools import partial

import torch

from base import legacy
from evidence import Evidence, independent_sum, match_loss
from knowledge import paired, distill, GradProbe

VIEWS = ("global", "local")


@dataclass
class Terms:
    segmentation: torch.Tensor
    kd: torch.Tensor
    spatial: torch.Tensor

    @property
    def auxiliary(self):
        return self.kd+self.spatial


class Objective:
    def __init__(self, model, a, ignore, totals, probe_step, has_queries):
        self.model = model
        self.a = a
        self.ignore = ignore
        self.totals = totals
        self.views = sum(n > 0 for n in totals)
        self.evidence = isinstance(model, Evidence)
        self.forward = model.paired if self.evidence else partial(paired, model)
        self.spatial = self.evidence and model.config.supervise
        self.bce = a.bce if self.evidence else 0.
        if self.evidence and has_queries != model.config.anchor_kd:
            raise ValueError("Anchor KD configuration and auxiliary queries differ")
        self.coverage = {} if self.spatial and probe_step else None
        self.probe = None
        if has_queries and probe_step:
            self.probe = GradProbe(model.head, semantic_only=self.evidence)

    def __call__(self, outputs, batch, queries, fraction):
        gl, fused, states = outputs
        seg = gl.new_zeros(())
        ce_total, bce_total = seg, seg
        for z, v, den in zip((gl, fused), VIEWS, self.totals):
            y = batch[v+"_label"]
            scale = self.views*max(1, den)
            ce = legacy.ce_sum(z, y, self.ignore)
            bce = self.bce * independent_sum(z, y, self.ignore) if self.bce else gl.new_zeros(())
            if v=="local" and getattr(self.a,"treatment","TS00")=="TS04":
                local = states[1]["local_logits"]
                ce = .8*ce + .2*legacy.ce_sum(local,y,self.ignore)
                if self.bce:
                    bce = .8*bce + .2*self.bce*independent_sum(local,y,self.ignore)
            seg = seg + (ce + bce)/scale
            ce_total = ce_total + ce.detach()/scale
            bce_total = bce_total + bce.detach()/scale

        kd = spatial = gl.new_zeros(())
        details = {}
        if queries is not None:
            d, details = distill(self.model.head, states, queries, self.a.delta,
                                 semantic_only=self.evidence)
            kd = d * (self.a.kd*fraction)
            if self.probe:
                self.probe.add(seg, kd)
        if self.spatial:
            pairs = [match_loss(s["weights"], batch[v+"_mass"], batch[v+"_label"],
                                s["grid"], self.ignore, self.a.purity, self.coverage, v)
                     for s, v in zip(states, VIEWS)]
            spatial = sum(p[0] for p in pairs)*(.5*fraction*self.a.space)
            details["spatial_coverage"] = .5*sum(p[1] for p in pairs)
        # These are already normalized across the effective batch.
        parts = dict(ce=ce_total, weighted_bce=bce_total, weighted_kd=kd.detach(),
                     weighted_space=spatial.detach())
        return Terms(seg, kd, spatial), details, parts
