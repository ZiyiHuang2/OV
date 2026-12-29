"""Text interventions with fixed target class slots and checkpoint."""
import json
import math
from pathlib import Path
from statistics import mean
import torch
from torch.nn import functional as F
import run_mseries as ms
from supervision import HELD

MODES = ("T0", "repeat", "T1", "T2", "T3", "T4", "T5")


def extra_rows(classes, prompts, mode, path):
    if mode == "T0":
        return None
    if mode == "repeat":
        return [[p.format(c) for p in prompts[:2]] for c in classes]
    spec = json.loads(path.read_text(encoding="utf-8"))
    rows = [spec[c] for c in classes]
    if any(not isinstance(row, list) or len(row) != 2 or
           any(not isinstance(s, str) or not s.strip() for s in row) for row in rows):
        raise ValueError("Provide exactly two phrases for each class")
    return rows[-1:] + rows[:-1] if mode == "T4" else rows


@torch.no_grad()
def banks(a, model, classes):
    extra = extra_rows(classes, a.prompts, a.text_mode, a.phrases)
    if a.text_mode == "T5":
        # Each child has the same generic anchor mass as in T3.
        trials = [[[row[j], row[j]] for row in extra] for j in (0, 1)]
    else:
        trials = [extra]
    for trial in trials:
        additions = dict(zip(classes, trial)) if trial and a.text_side == "dino" else None
        anchor, tokens, _ = ms.build_text_bank(model.encoder, classes, a.prompts, additions)
        if additions:
            anchor = F.normalize(tokens.mean(1), dim=-1)
        if a.variant in ("V2","R1"):
            tower = model.clip_tower
            if a.text_side == "clip" and trial:
                import clip
                phrases = [s for c, row in zip(classes, trial)
                           for s in [p.format(c) for p in a.prompts] + row]
                ids = clip.tokenize(phrases).to(tower.clip_mean.device)
                z = F.normalize(tower.clip.encode_text(ids).float(), dim=-1)
                clip_text = F.normalize(z.reshape(len(classes), -1, z.shape[-1]).mean(1), dim=-1)
            else:
                clip_text = tower.text_features(classes, a.prompts)
            yield anchor, clip_text
        elif a.variant in ("Vcap", "V1", "V3", "R0"):
            yield anchor, None
        else:
            yield anchor, None, None


class TwoReads(torch.nn.Module):
    def __init__(self, model, pair):
        super().__init__()
        self.model, self.pair = model, pair

    def forward(self, x, bank):
        logits = torch.stack([self.model(x, b)["logits"].float() for b in self.pair])
        return {"logits": torch.logsumexp(logits, dim=0) - math.log(2)}


def holdout(scores, split):
    held = set(HELD[split])
    if len(scores) != 15 or not held.issubset(scores):
        raise ValueError("Expected full iSAID vocabulary")
    def group(names):
        values = [scores[c] for c in names if scores[c] is not None]
        return mean(values) if len(values) == len(names) else None
    r, h = group(set(scores)-held), group(held)
    harmonic = None if None in (r,h) else (2*r*h/(r+h) if r+h else 0.)
    return dict(reference12=r, held3=h, harmonic=harmonic,
                missing=sorted(c for c,v in scores.items() if v is None))


def evaluate(a, model, data, state, device):
    choices = list(banks(a, model, data.classes))
    if len(choices) == 2:
        model = TwoReads(model, choices)
    ms.evaluate(a, model, data, choices[0], state, device)
    path = a.output/"report.json"
    result = json.loads(path.read_text())
    result.update(variant=a.variant, split=a.split, text_mode=a.text_mode, text_side=a.text_side,
                  phrases_sha256=ms.sha256_file(a.phrases) if a.phrases else None,
                  reads=len(choices), eval_code=ms.sha256_file(Path(__file__)))
    if a.variant in ("R0","R1"):
        result.update(source=None, decode_resolution="native",
                      pretrained=result.pop("checkpoint_training"))
    if a.split and a.manifest.resolve() == a.rs_manifest.resolve():
        result["holdout"] = holdout(result["class_iou"], a.split)
    ms.report(path, result)
