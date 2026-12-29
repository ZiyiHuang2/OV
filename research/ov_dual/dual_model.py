"""V1/V2/V3: keep A04's native reference separate from the trainable CLIP residual."""
import torch
from torch import nn
from torch.nn import functional as F

from next_model import NextModel
from text_bank import build_text_bank


def proxy_values(guidance, values):
    """Read CLIP values at similar DINO locations, retaining the local observation."""
    if guidance.shape[:2] != values.shape[:2]:
        raise ValueError("Proxy grid mismatch")
    if guidance.size(1) == 1:
        return values
    unit = F.normalize(guidance.float(), dim=-1)
    scores = unit @ unit.transpose(1, 2)
    scores.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    sims, idx = scores.topk(min(8, scores.size(-1)-1), dim=-1)
    weights = (sims * guidance.size(-1)**.5).softmax(-1)
    # Do not force a solitary object to borrow from unrelated patches.
    weights = weights * sims.clamp(0, 1)
    affinity = torch.zeros_like(scores).scatter_(-1, idx, weights)
    return values + affinity.to(values.dtype) @ values


@torch.no_grad()
def proxy_clip(tower, images, guidance):
    from region_model import clip_prefix
    visual = tower.clip.visual
    block = visual.transformer.resblocks[-1]
    x = clip_prefix(tower, images)[1:].transpose(0, 1)
    # Replace final CLIP QK routing before spatial information is mixed.
    attn = block.attn
    value = F.linear(block.ln_1(x), attn.in_proj_weight.chunk(3)[2],
                     attn.in_proj_bias.chunk(3)[2])
    read = proxy_values(guidance, value)
    return F.normalize((visual.ln_post(attn.out_proj(read)) @ visual.proj).float(), dim=-1)


class DualModel(NextModel):
    def __init__(self, encoder, clip_path, variant, rank=64, size=384):
        if variant not in ("Vcap", "V1", "V2", "V3"):
            raise ValueError(variant)
        super().__init__(encoder, "A04-P10", rank, size)
        self.variant = variant
        if variant == "Vcap":
            self.head.dino_projection = nn.Sequential(
                nn.Linear(encoder.dim, 256, bias=False),
                nn.Linear(256, encoder.dim, bias=False))
            nn.init.zeros_(self.head.dino_projection[-1].weight)
            return
        # load_encoder installs the pinned dinov3 checkout before this import.
        from clip_dinov3.model import DualPatchSegmenter, CLIP_WIDTH
        self.clip_tower = DualPatchSegmenter(clip_path, None, size).requires_grad_(False)
        # The existing optimizer and export/restore both own model.head.
        self.head.clip_projection = nn.Linear(CLIP_WIDTH, encoder.dim, bias=False)
        nn.init.zeros_(self.head.clip_projection.weight)

    @torch.no_grad()
    def make_bank(self, classes, prompts):
        text = build_text_bank(self.encoder, classes, prompts)[0]
        clip_text = self.clip_tower.text_features(classes, prompts) if self.variant == "V2" else None
        return text, clip_text

    @torch.no_grad()
    def clip_features(self, images, clip_text):
        tower = self.clip_tower
        patches = tower.clip_tokens(tower.resize_rgb(images))[:, 1:].float()
        patches = F.normalize(patches, dim=-1)
        if self.variant == "V2":
            # Text-conditioned context in CLIP space, invariant to class order.
            scale = tower.clip.logit_scale.exp().clamp(max=100)
            weights = (scale * (patches @ clip_text.T)).softmax(-1)
            patches = F.normalize(patches + weights @ clip_text, dim=-1)
        return patches

    def forward(self, images, bank):
        text, clip_text = bank
        raw, layers, grid = self.encoder(images, self.size)
        if self.variant == "Vcap":
            delta = self.head.dino_projection(F.normalize(raw, dim=-1) * raw.shape[-1] ** 0.5)
        else:
            patches = (proxy_clip(self.clip_tower, images, layers[-2]) if self.variant == "V3"
                       else self.clip_features(images, clip_text))
            if patches.shape[:2] != raw.shape[:2]:
                raise ValueError("CLIP and DINO patch grids must match")
            delta = self.head.clip_projection(patches * patches.shape[-1] ** 0.5)
        # Only the last projected layer changes. Native logits still use raw.
        fused = (*layers[:-1], layers[-1] + delta)
        return self.head(raw, fused, text, grid, images.shape[-2:], self.encoder.scale)

    def export(self):
        return {**super().export(), "variant": self.variant}

    def restore(self, state):
        if state["variant"] != self.variant:
            raise ValueError("Dual branch mismatch")
        super().restore(state)
