"""Native-preserving visual tail adaptation; no additional pretrained tower."""
from contextlib import contextmanager

import torch
from torch import nn

from next_core import NextHead
from encoder import QVDelta


class ReferenceQV(QVDelta):
    """A single original QKV base, with a switchable trainable Q/V delta."""
    def __init__(self, base):
        super().__init__(base)
        self.reference = False

    def forward(self, x):
        return self.base(x) if self.reference else super().forward(x)


def enable_tail_qv(encoder):
    if encoder.qv_names:
        raise ValueError("Load a frozen encoder before installing reference adapters")
    for i in range(len(encoder.backbone.blocks)-2, len(encoder.backbone.blocks)):
        block = encoder.backbone.blocks[i]
        block.attn.qkv = ReferenceQV(block.attn.qkv)
        encoder.qv_names.append(f"backbone.blocks.{i}.attn.qkv.delta")


@contextmanager
def native_mode(encoder):
    modules = [m for m in encoder.modules() if isinstance(m, ReferenceQV)]
    old = [m.reference for m in modules]
    try:
        for m in modules:
            m.reference = True
        yield
    finally:
        for m, state in zip(modules, old):
            m.reference = state


class NextModel(nn.Module):
    def __init__(self, encoder, arm, rank=64, size=384, tune="frozen", anyup=None, decode_resolution="grid4"):
        super().__init__()
        if tune not in ("frozen", "tail-qv"):
            raise ValueError(tune)
        if tune != "frozen" and arm not in ("M02", "M04", "M05", "M06"):
            raise ValueError("Reference-preserving tuning is supported by the new heads only")
        self.encoder, self.arm, self.size, self.tune = encoder, arm, size, tune
        if tune == "tail-qv":
            enable_tail_qv(encoder)
        self.anyup = anyup.requires_grad_(False).eval() if anyup is not None else None
        self.head = NextHead(arm, encoder.dim, rank, upsampler="anyup" if anyup is not None else "guided",
                             decode_resolution=decode_resolution)
        self.needs_rgb = anyup is not None or decode_resolution == "full"

    def train(self, mode=True):
        super().train(mode)
        if self.anyup is not None:
            self.anyup.eval()
        return self

    def forward(self, images, bank):
        text, prototypes, mask = bank
        raw, layers, grid = self.encoder(images, self.size)
        native_raw = raw
        if self.tune == "tail-qv":
            # Recompute with Q/V deltas bypassed, only one frozen weight copy.
            # No claim that a fine-tuned representation itself is native.
            with torch.no_grad(), native_mode(self.encoder):
                native_raw, _, _ = self.encoder(images, self.size)
        return self.head(raw, layers, text, grid, images.shape[-2:], self.encoder.scale,
                         native_raw=native_raw, prototypes=prototypes, prototype_mask=mask,
                         upsampler=self.anyup, rgb=self.encoder.preprocess(images,self.size)
                         if self.needs_rgb else None)

    def export(self):
        return {"head": self.head.state_dict(),
                "encoder_delta": {n: p.detach() for n, p in self.encoder.named_parameters()
                                  if p.requires_grad}}

    def restore(self, state):
        self.head.load_state_dict(state["head"], strict=True)
        params = {n: p for n, p in self.encoder.named_parameters() if p.requires_grad}
        if params.keys() != state["encoder_delta"].keys():
            raise ValueError("Tail adapter checkpoint mismatch")
        with torch.no_grad():
            for n, p in params.items():
                src = state["encoder_delta"][n]
                if src.shape != p.shape:
                    raise ValueError(f"Invalid checkpoint shape: {n}")
                p.copy_(src)
