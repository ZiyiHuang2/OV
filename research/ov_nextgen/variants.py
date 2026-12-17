"""Immutable experimental factors. Arm IDs belong to this registry, not the math."""
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class EvidenceConfig:
    learned: bool = False
    probability_mix: bool = False
    probability_resize: bool = False
    supervise: bool = False
    detach: bool = False
    geometric_prior: bool = False
    narrow: bool = False
    anchor_kd: bool = False
    operator: str = "legacy"
    detail: bool = False
    magnitude: bool = False

    def __post_init__(self):
        if self.operator not in ("legacy", "conv", "select", "similarity", "point"):
            raise ValueError("Unknown spatial operator")
        if self.operator != "legacy" and (not self.learned or not self.geometric_prior
                                        or self.probability_mix or self.supervise):
            raise ValueError("X operators require the common logit and geometric protocol")
        if self.magnitude and not self.detail:
            raise ValueError("Magnitude requires the detail branch")
        if self.detail and self.operator != "similarity":
            raise ValueError("Detail requires the similarity control")
        if not self.learned and (self.geometric_prior or self.supervise or self.probability_mix):
            raise ValueError("Requested operation needs a learned kernel")
        if self.detach and not self.supervise:
            raise ValueError("Detached spatial kernels require an explicit training signal")
        if self.probability_resize and not self.probability_mix:
            raise ValueError("Probability resize requires a probability field")


K_ARMS = ("K0", "K1", "K2", "K3")
E_ARMS = ("E00", "E01", "E02", "E03", "E04")
base = EvidenceConfig()
kernel = replace(base, learned=True)
mixed = replace(kernel, probability_mix=True)
full = replace(mixed, probability_resize=True)
spatial = replace(full, supervise=True)
separated = replace(spatial, detach=True)
E_CONFIGS = {
    "E00": base, "E01": kernel, "E02": full, "E03": spatial, "E04": separated,
    "E02-P": mixed,                    # same logit resize as E01
    "E00-L": replace(base, narrow=True),
    "E01-G": replace(kernel, geometric_prior=True),
    "E04-K1": replace(separated, anchor_kd=True),
}
x_base = replace(kernel, geometric_prior=True, operator="conv")
X_CONFIGS = {
    "X0": x_base,
    "XL": replace(x_base, operator="select"),
    "XQ": replace(x_base, operator="similarity"),
    "XP": replace(x_base, operator="point"),
    "XQ-R": replace(x_base, operator="similarity", detail=True),
    "XQ-A": replace(x_base, operator="similarity", detail=True, magnitude=True),
}
E_CONFIGS.update(X_CONFIGS)
ARMS = K_ARMS + tuple(E_CONFIGS)


def factors(arm):
    if arm in K_ARMS:
        return {"architecture": "N00", "kd_pool": dict(zip(K_ARMS, ("off", "source", "equal", "wide")))[arm]}
    return {"architecture": "Evidence", **asdict(E_CONFIGS[arm])}
