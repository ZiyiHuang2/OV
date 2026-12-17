"""Fail closed on causal ablations. Overview comparisons are explicitly descriptive."""
from base import SCHEMA, key, unique
from variants import ARMS, factors


# The order defines the sign of the reported difference.
PAIRS = {
    ("E01-G", "X0"): "zero initialization of spatial output",
    ("X0", "XL"): "selective depthwise context",
    ("X0", "XQ"): "explicit neighbor similarity readout",
    ("X0", "XP"): "bounded continuous point readout",
    ("XQ-R", "XQ-A"): "signed versus magnitude of highpass input",
    ("XQ", "XQ-A"): "bounded magnitude-conditioned detail residual",
    ("XQ", "XQ-R"): "bounded text-conditioned RGB detail residual",
    ("K0", "K1"): "source KD",
    ("K1", "K2"): "auxiliary vocabulary content",
    ("K2", "K3"): "nested vocabulary size at fixed query count",
    ("E00-CE", "E00"): "independent BCE",
    ("E00", "E00-L"): "semantic projection hidden width",
    ("E00", "E01"): "learned spatial weights",
    ("E01", "E01-G"): "geometric log prior",
    ("E01", "E02-P"): "probability mixing on the learned grid",
    ("E02-P", "E02"): "probability interpolation on the output grid",
    ("E02", "E03"): "explicit spatial loss",
    ("E03", "E04"): "stop segmentation gradients to spatial weights",
    ("E04", "E04-K1"): "source anchor KD",
}


def label(meta):
    if meta["arm"] == "E00" and meta["recipe"]["bce"] == 0:
        return "E00-CE"
    return meta["arm"]


def check_run(row):
    meta = row["checkpoint_training"]
    if row.get("module_intervention"):
        raise ValueError("Interventions require sensitivity, not ablate")
    if (meta["schema"] != SCHEMA or row["schema"] != SCHEMA
            or not row.get("completed_source_run") or row.get("limit") is not None
            or meta["train_limit"] is not None or meta["val_limit"] is not None
            or row.get("stress_only") or "stages" in row):
        raise ValueError("Require full OV TS train_report.json, best.pt and unabridged eval")
    arm = meta["arm"]
    if arm not in ARMS or meta["factors"] != factors(arm):
        raise ValueError("Unrecognized experimental factors")
    if row.get("miou_percent") is None:
        raise ValueError("No score")
    spec = meta["vocabulary"]
    train = meta["source"]["classes"]
    pool = spec["names"]
    seen, names, held = unique(train), unique(pool), unique(spec["heldout"])
    if (names | seen) & held:
        raise ValueError("Holdout conflict")
    if arm in ("K1", "E04-K1"):
        if pool != train:
            raise ValueError("Expected source queries")
    elif arm in ("K2", "K3"):
        if not held or not spec["file_sha256"] or seen & names or len(pool) != (
                len(train) if arm == "K2" else 128):
            raise ValueError("Invalid expanded pool")
    elif pool:
        raise ValueError("Non-KD control contains queries")
    if pool and not 1 <= meta["recipe"]["queries"] <= len(pool):
        raise ValueError("Invalid sampled count")
    return label(meta)


def strict_pair(rows):
    if len(rows) != 2:
        raise ValueError("Supply a pair, or use overview for a descriptive table")
    names = tuple(check_run(r) for r in rows)
    from strategy import OPTIONS
    ts = tuple(row["checkpoint_training"].get("treatment") for row in rows)
    if any(t not in OPTIONS for t in ts):
        raise ValueError("Unknown strategy")
    strategy_pair = names[0] == names[1] and ts[0] == "TS00" and ts[1] != "TS00"
    if not strategy_pair and ts[0] != ts[1]:
        raise ValueError("Only compare a single training change against TS00 on the same arm")
    if not strategy_pair and names not in PAIRS:
        raise ValueError(f"Unregistered or reversed contrast {names}. Use overview for multiple changes")
    for field in ("dataset", "mode", "window", "stride", "fraction", "rotations", "precision",
                  "next_code", "manifest_sha256"):
        if rows[0][field] != rows[1][field]:
            raise ValueError(f"Evaluation mismatch: {field}")
    if ("binary" in rows[0]) != ("binary" in rows[1]):
        raise ValueError("Both reports must use the same binary protocol")
    if ("components" in rows[0]) != ("components" in rows[1]):
        raise ValueError("Region evaluation protocols differ")
    left, right = [r["checkpoint_training"] for r in rows]
    for k in (set(left) | set(right)) - {"arm", "factors", "vocabulary", "recipe"}:
        if strategy_pair and k == "treatment":
            continue
        if k not in left or k not in right or left[k] != right[k]:
            raise ValueError(f"Training mismatch: {k}")
    for k in set(left["recipe"]) | set(right["recipe"]):
        if k == "bce" and names == ("E00-CE", "E00"):
            continue
        if left["recipe"][k] != right["recipe"][k]:
            raise ValueError(f"Recipe mismatch: {k}")
    a, b = left["vocabulary"], right["vocabulary"]
    if strategy_pair and a != b:
        raise ValueError("Training vocabulary mismatch")
    if names == ("K2", "K3"):
        if (a["file_sha256"] != b["parent_sha256"] or not set(a["names"]) < set(b["names"])
                or set(a["heldout"]) != set(b["heldout"])):
            raise ValueError("K3 parent, names or heldout do not match K2")
    if a["heldout"] and b["heldout"] and set(a["heldout"]) != set(b["heldout"]):
        raise ValueError("Different protected concepts")
    unseen = {key(c) for c in (rows[0].get("groups") or {}).get("unseen", [])}
    for vocab in (a, b):
        if vocab["heldout"] and not unseen <= unique(vocab["heldout"]):
            raise ValueError("Unprotected unseen concepts")
    if strategy_pair:
        names = tuple(f"{name}/{t}" for name,t in zip(names,ts))
    return dict(control=names[0], treatment=names[1], factor="training strategy" if strategy_pair else PAIRS[names],
                delta_pp=rows[1]["miou_percent"]-rows[0]["miou_percent"],
                unseen_group_declared=bool(unseen))
