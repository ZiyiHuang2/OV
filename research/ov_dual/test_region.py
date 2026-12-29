"""CPU smoke with frozen project weights and a synthetic RGB batch."""
import torch

from region_model import RegionModel, clip_prefix, region_delta
from text_bank import build_text_bank


@torch.no_grad()
def check(encoder, clip_path, images, classes, prompts):
    baseline = RegionModel(encoder, None, 384, "R0").to(images.device).eval()
    model = RegionModel(encoder, clip_path, 384, "R1").to(images.device).eval()
    tower = model.clip_tower
    dino = build_text_bank(encoder, classes, prompts)[0]
    text = tower.text_features(classes, prompts)
    ref = baseline(images, (dino, None))
    out = model(images, (dino, text))
    assert not hasattr(baseline, "clip_tower")
    assert torch.equal(ref["native_logits"], out["native_logits"])
    assert torch.equal(ref["coarse_logits"], ref["native_logits"])
    assert torch.isfinite(out["logits"]).all()
    assert not torch.equal(ref["logits"], out["logits"])
    prefix = clip_prefix(tower, images)
    visual = tower.clip.visual
    full = visual.transformer.resblocks[-1](prefix).transpose(0, 1)
    torch.testing.assert_close(visual.ln_post(full) @ visual.proj,
                               tower.clip_tokens(tower.resize_rgb(images)))
    masks = ref["native_logits"].flatten(2).transpose(1, 2).softmax(-1)
    delta = region_delta(tower, prefix, masks, text)
    permuted = region_delta(tower, prefix, masks.flip(-1), text.flip(0))
    torch.testing.assert_close(delta, permuted.flip(-1), atol=1e-4, rtol=1e-4)
    flat = torch.full_like(masks, 1. / len(classes))
    assert region_delta(tower, prefix, flat, text).abs().max() < 1e-4
    print("R0/R1 passed, max logit change", delta.abs().max().item(), flush=True)
