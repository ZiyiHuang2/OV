"""Explicit, auditable experiment arms. No implicit inheritance from historical C-series."""
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Variant:
    name: str
    interaction: str = "none"
    layer_match: str = "single"
    anchor: bool = False
    region: bool = False
    aggregation: str = "none"
    supervision: str = "ce"
    tune_qv: bool = False

_BASE = Variant("A00")
VARIANTS = {v.name: v for v in (
    _BASE,
    replace(_BASE, name="A01", interaction="text_to_visual"),
    replace(_BASE, name="A02", interaction="visual_to_text"),
    replace(_BASE, name="A03", interaction="both"),
    replace(_BASE, name="A04", interaction="both", anchor=True),
    replace(_BASE, name="A05-Fixed", interaction="both", layer_match="fixed"),
    replace(_BASE, name="A05-Dynamic", interaction="both", layer_match="dynamic"),
    replace(_BASE, name="B01", region=True),
    # B02 defaults to A03; --interaction-base selects an audited A arm instead.
    replace(_BASE, name="B02", interaction="both", region=True),
    replace(_BASE, name="C-X01", aggregation="serial"),
    replace(_BASE, name="C-X02", aggregation="parallel"),
    replace(_BASE, name="T01", supervision="bce"),
    replace(_BASE, name="T02", supervision="region"),
    replace(_BASE, name="T03", supervision="region_both"),
    replace(_BASE, name="T04", supervision="class_both"),
    replace(_BASE, name="T05", tune_qv=True),
    replace(_BASE, name="T06", supervision="patch"),
)}
A_ARMS = tuple(n for n in VARIANTS if n.startswith("A"))
T_ARMS = tuple(n for n in VARIANTS if n.startswith("T"))
C_ARMS = ("C-X01", "C-X02")


def resolve(name, interaction_base=None, combination=()):
    """Two reserved combinations require explicit, pre-registered component choices."""
    if name == "B02":
        if combination:
            raise ValueError("B02 does not accept composition")
        base = interaction_base or "A03"
        if base not in A_ARMS or base == "A00":
            raise ValueError("B02 needs an A01–A05 interaction arm")
        return replace(VARIANTS[base], name=name, region=True)
    if name in ("M01", "M02"):
        if interaction_base or not combination or len(set(combination)) != len(combination):
            raise ValueError("Specify unique composition arms for M01/M02")
        a = [x for x in combination if x in A_ARMS]
        t = [x for x in combination if x in T_ARMS]
        c = [x for x in combination if x in C_ARMS]
        if len(a) != 1 or len(t) > 1 or len(c) > 1 or set(combination)-set(a+t+c+["B01"]):
            raise ValueError("Composition needs one A arm, optionally B01, one C and one T")
        if len(combination) < 2:
            raise ValueError("Composition must add an independent mechanism")
        base = VARIANTS[a[0]]
        sup = VARIANTS[t[0]] if t else _BASE
        if base.anchor and sup.tune_qv:
            raise ValueError("A04 + T05 would no longer have an untouched native anchor; needs a separate frozen teacher")
        # Auxiliary supervision is defined on the shared, pre-interaction adapted
        # visual features; it does not consume updated per-image text queries.
        return replace(base, name=name, region="B01" in combination,
                       aggregation=VARIANTS[c[0]].aggregation if c else "none",
                       supervision=sup.supervision, tune_qv=sup.tune_qv)
    if interaction_base or combination:
        raise ValueError("Overrides allowed only for B02 or explicit compositions")
    return VARIANTS[name]
