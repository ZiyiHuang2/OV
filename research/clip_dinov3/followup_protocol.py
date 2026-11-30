"""Validation of archived view references and independently selected thresholds."""
import json
from math import isfinite

from followup_semantic import PROPOSAL_SOURCES, RECOVERY_RULES
from isaid_protocol import file_sha256, sample_ids_sha256


def recovery_settings(args):
    return {key: getattr(args, key) for key in ("topk", "radius", "affinity", "peaks", "proposal_floor")}


def load_threshold_lock(path, identity, sample_ids, settings):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("schema") != 1 or lock.get("protocol") != "proxy-development":
        raise ValueError("Expected a schema-1 proxy-development threshold lock")
    dev = lock["development"]
    dev_ids = dev["sample_ids"]
    if (not dev_ids or len(set(dev_ids)) != len(dev_ids)
            or dev["images"] != len(dev_ids) or dev["sample_ids_sha256"] != sample_ids_sha256(dev_ids)):
        raise ValueError("Threshold lock development sample identity does not match its records")
    if lock["recovery_settings"] != settings or any(dev[key] != identity[key] for key in ("size", "weights", "prompt")):
        raise ValueError("Development and evaluation use different recovery settings")
    if dev["manifest_sha256"] == identity["manifest_sha256"] or set(dev_ids) & set(sample_ids):
        raise ValueError("Threshold development and evaluation share validation samples")
    if not dev["held_classes"] or set(dev["held_classes"]) & set(identity["held_classes"]):
        raise ValueError("Use development proxy classes disjoint from the evaluation held classes")
    thresholds = lock["thresholds"]
    if set(thresholds) != set(PROPOSAL_SOURCES):
        raise ValueError("Threshold lock must include both proposal sources")
    for rows in thresholds.values():
        if set(rows) != set(RECOVERY_RULES) or any(value is not None and (
            type(value) not in (int, float) or not isfinite(value)
        ) for value in rows.values()):
            raise ValueError("Threshold lock must contain a finite threshold or null per rule")
    return thresholds, {
        "sha256": file_sha256(path),
        "development": {key: value for key, value in dev.items() if key != "sample_ids"},
    }


def load_view_reference(path, identity, window, stride):
    reference = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "checkpoint_sha256": identity["checkpoint"]["sha256"],
        "sample_ids_sha256": identity["sample_ids_sha256"],
        "images": identity["images"], "eval_classes": identity["eval_classes"],
        "size": identity["size"], "window": window, "stride": stride,
    }
    if reference.get("schema") != 1:
        raise ValueError("Expected a schema-1 view reference")
    mismatches = [key for key, value in expected.items() if reference.get(key) != value]
    if mismatches:
        raise ValueError("Archived view identity differs in " + ", ".join(mismatches))
    if ("manifest_sha256" in reference
            and reference["manifest_sha256"] != identity["manifest_sha256"]):
        raise ValueError("Archived validation manifest SHA-256 differs")
    arms = reference["arms"]
    if set(arms) not in ({"whole", "sliding"}, {"whole", "sliding", "whole_plus_sliding"}):
        raise ValueError("View reference requires whole and sliding endpoints")
    for arm in arms.values():
        ious = arm["class_iou_percent"]
        if set(ious) != set(expected["eval_classes"]):
            raise ValueError("Archived per-class IoU must cover the complete evaluation vocabulary")
        score = arm["miou_percent"]
        if (type(score) not in (int, float) or not 0 <= score <= 100
                or any(value is not None and (type(value) not in (int, float) or not 0 <= value <= 100)
                       for value in ious.values())):
            raise ValueError("Archived IoUs must be percentages")
    return arms, file_sha256(path)


def check_view_metrics(arms, reference, tolerance):
    checks = {}
    for mode, expected in reference.items():
        observed = arms[mode]
        score = observed["miou_percent"]
        delta = score - expected["miou_percent"] if score is not None else None
        row = {"reference_percent": expected["miou_percent"], "difference_pp": delta,
               "pass": delta is not None and abs(delta) <= tolerance}
        if "class_iou_percent" in expected:
            differences = {}
            for name, value in expected["class_iou_percent"].items():
                actual = observed["class_iou_percent"][name]
                difference = actual - value if actual is not None and value is not None else None
                differences[name] = difference
                class_matches = (actual is None and value is None) if difference is None else abs(difference) <= tolerance
                row["pass"] = row["pass"] and class_matches
            row["class_differences_pp"] = differences
        checks[mode] = row
    return checks
