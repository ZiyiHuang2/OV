"""Read-only bridge to the pinned N-series checkout. No global patches."""
from pathlib import Path
import sys
import json
import unicodedata
import re

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ov_transfer_multiview"))
import run_nseries as legacy
import torch

from variants import K_ARMS, E_ARMS, E_CONFIGS, factors

SCHEMA = "nextgen-ts-1"
V1_CODE = {
    "audit.py": "92c90174a3f2bfe66e42811e8c2bf473600e1a6c5ad1ea25aa82f21adf170281",
    "base.py": "370a11986a8fee91230d161867ab96fdd3fab7e2f116d07c74a08e4f88ad0c92",
    "compare.py": "66a37e6f45cae6d5633f886b95cc9cffd1fb7e6a590275dfd3f7719dcf3d125c",
    "engine.py": "bf6af1299f85001141ec98815ca3e2e18f39bdeaa70bebe84c66dd407de31144",
    "evidence.py": "ca9043405383fca64fb6562aad7356bd774f8bab0dd95bd2837e4c5bc58755e5",
    "knowledge.py": "d84106d0cf2e0c8a7308e4fd36cd5c0ff934e3dea99b40b6852d566b5dc1382c",
    "probes.py": "622a9b0f6ba533d0c218b5f299ef7b41fc11bc484a279f48e6927f814aa564de",
    "smoke384.py": "67f423c799b00a40179f65feec7bb422800ffd12465a7833d545782e98380e6a",
    "train.py": "58d6714097b86c7cd16af9314a80860ff5a5294995fef41c074d0a6478ad38fe"
}

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def key(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("Empty class name")
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def unique(words):
    if not isinstance(words, list):
        raise ValueError("Expected a list of names")
    names = {key(s) for s in words}
    if len(names) != len(words) or "" in names:
        raise ValueError("Duplicate/empty normalized concepts")
    return names


def bank(arm, classes, path, count, parent=None):
    """A training-time deny-list. Semantic synonyms require human review."""
    if arm in ("K2", "K3") and not path:
        raise ValueError("Expansion needs an audited vocabulary file")
    spec = read(path) if path else {"aux": [], "heldout": []}
    aux, held = spec["aux"], spec["heldout"]
    source, expansion, blocked = unique(classes), unique(aux), unique(held)
    overlap = (source & expansion) | ((source | expansion) & blocked)
    if overlap:
        raise ValueError(f"Vocabulary overlap: {sorted(overlap)}")
    families = spec.get("semantic_groups", {})
    if not isinstance(families, dict):
        raise ValueError("semantic_groups must map terms to lists of aliases")
    for name, words in families.items():
        if not isinstance(words, list):
            raise ValueError("Expected a list of related names")
        cluster = unique([name, *words])
        # Mark known related concepts conservatively. No inferred ontology.
        if (cluster & blocked and cluster & (source | expansion)) or (
                cluster & source and cluster & expansion):
            raise ValueError(f"Declared semantic overlap: {name}")
    if arm in ("K2", "K3"):
        if not held or spec.get("reviewed") is not True:
            raise ValueError("Supply a reviewed list and a nonempty heldout list")
        expected = len(classes) if arm == "K2" else 128
        if len(aux) != expected:
            raise ValueError(f"{arm} requires {expected} extra concepts")
    if parent and arm != "K3":
        raise ValueError("Parent vocabulary applies to K3 only")
    prior = None
    if arm == "K3":
        if not parent:
            raise ValueError("K3 requires --parent-vocab with the reviewed K2 vocabulary")
        small = bank("K2", classes, parent, count)
        if not set(small["names"]) < set(aux) or set(small["heldout"]) != set(held):
            raise ValueError("K3 must strictly contain K2 with identical heldout terms")
        if read(parent).get("semantic_groups", {}) != families:
            raise ValueError("K2/K3 require the same reviewed semantic groups")
        prior = small["file_sha256"]
    use_source = arm == "K1" or (arm in E_CONFIGS and E_CONFIGS[arm].anchor_kd)
    names = classes if use_source else aux if arm in ("K2", "K3") else []
    if names and not 1 <= count <= len(names):
        raise ValueError("Invalid auxiliary sample count")
    return dict(names=names, heldout=held, parent_sha256=prior, file_sha256=legacy.sha256_file(path) if path else None)


def sample_ids(length, count, seed, step):
    # Restart-safe, no coupling to initialization, data loader or microbatch RNG.
    return torch.randperm(length, generator=torch.Generator().manual_seed(
        (seed * 1000003 + step) % (2**63)))[:count]


# Training, model loading and report comparison have different dependencies.
MODEL = ("crop_replay", "strategy", "spatial_ops", "base", "variants", "evidence", "engine", "knowledge", "detail_metrics")
TRAIN = MODEL + ("train", "ke_losses", "monitor")
EVAL = MODEL + ("train", "regions", "query_eval", "probes", "intervene")


def hashes(scope="train"):
    names = {"train": TRAIN, "model": MODEL, "eval": EVAL}[scope]
    return {n+".py": legacy.sha256_file(ROOT/(n+".py")) for n in names}


def compatible(m):
    if m["schema"] == legacy.SCHEMA:
        return True
    if m["schema"] == "nextgen-ke-1":
        return m["next_code"] == V1_CODE
    if m["schema"] == "nextgen-ke-1.1":
        return m["next_code"] == read(ROOT/"v11_code.json")
    if m["schema"] == "nextgen-ke-1.2":
        return m["next_code"] == read(ROOT/"v12_code.json") and m["arm"] in (
            *K_ARMS, *E_ARMS, "E02-P", "E00-L", "E01-G", "E04-K1")
    if m["schema"] == "nextgen-ke-1.3":
        return (m["arm"] in (*K_ARMS, *E_CONFIGS) and m.get("factors") == factors(m["arm"])
                and m["next_code"] == read(ROOT/"v13_code.json"))
    if m["schema"] != SCHEMA:
        return False
    return (m.get("factors") == factors(m["arm"]) and
            all(m["next_code"].get(k) == v for k, v in hashes("model").items()))


def verify(state, source, name, weights, limited=False):
    m = state["meta"]
    if (state["kind"] != "eval" or not compatible(m)
            or m["source"] != source or m["source_name"] != name
            or m["weights"] != weights or m["code"] != legacy.code_hashes()
            or m["prompts"] != list(legacy.PROMPTS)):
        raise ValueError("Checkpoint provenance mismatch")
    if (m["train_limit"] or m["val_limit"]) and not limited:
        raise ValueError("Smoke checkpoints require limited evaluation")
    return m
