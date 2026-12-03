"""Explicit local official AnyUp dependency. No downloads, no silent fallback."""
from pathlib import Path
import subprocess
import torch
from encoder import check_file


def load_anyup(repo, commit, weights, expected_hash):
    repo = Path(repo).resolve()
    current = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    dirty = subprocess.check_output(["git","-C",str(repo),"status","--porcelain","--untracked-files=no"],text=True).strip()
    if current != commit or dirty:
        raise ValueError("AnyUp checkout differs from requested clean commit")
    check_file(weights, expected_hash)
    model = torch.hub.load(str(repo), "anyup", source="local", pretrained=False, use_natten=False)
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    return model.requires_grad_(False).eval()
