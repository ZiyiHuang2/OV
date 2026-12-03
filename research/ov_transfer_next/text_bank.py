"""Common CAFe-DINO Table 8 prompts and optional per-class description bank."""
import torch
from torch.nn import functional as F

PROMPTS = (
    "a photo of {}", "an image of {}", "a photograph of {}", "a picture of {}",
    "a photo of a {}", "an image of a {}", "a photo of the {}", "an image of the {}",
    "a close-up photo of {}", "a cropped image featuring {}",
)
SINGLE = ("a photo of {}",)


@torch.no_grad()
def build_text_bank(encoder, classes, prompts=PROMPTS, descriptions=None, require_descriptions=False):
    if not classes or len(set(classes)) != len(classes) or not prompts:
        raise ValueError("Expected nonempty unique class names and prompt templates")
    descriptions = descriptions or {}
    if not isinstance(descriptions, dict):
        raise ValueError("Descriptions must map class names to lists of strings")
    rows = []
    for c in classes:
        extra = descriptions.get(c, [])
        if not isinstance(extra, list) or any(not isinstance(s, str) or not s.strip() for s in extra):
            raise ValueError(f"Invalid descriptions for {c!r}")
        if require_descriptions:
            generic = {p.format(c).strip().casefold() for p in prompts}
            meaningful = {s.strip().casefold() for s in extra} - generic - {c.strip().casefold()}
            if len(meaningful) < 2:
                raise ValueError(f"M06 requires at least two distinct class descriptions for {c!r}")
        rows.append([p.format(c) for p in prompts] + extra)
    chunks = []
    strings = [s for row in rows for s in row]
    for i in range(0, len(strings), 32):
        token = encoder.tokenizer.tokenize(strings[i:i+32]).to(encoder.mean.device)
        emb = encoder.text_model(token).float()
        if emb.ndim != 2 or emb.shape[1] != 2*encoder.dim:
            raise ValueError("Expected DINO.txt dense text embeddings")
        chunks.append(F.normalize(emb[:, encoder.dim:], dim=-1))
    bank = torch.cat(chunks).split([len(row) for row in rows])
    anchor = F.normalize(torch.stack([row[:len(prompts)].mean(0) for row in bank]), dim=-1)
    count = max(map(len, rows))
    padded = torch.stack([F.pad(row, (0, 0, 0, count-len(row))) for row in bank])
    mask = torch.arange(count, device=anchor.device)[None] < torch.tensor(
        [len(row) for row in rows], device=anchor.device)[:, None]
    return anchor, padded, mask
