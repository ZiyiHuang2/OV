"""CPU-only shape/gradient check. Synthetic inputs, never a performance benchmark."""
import json
import torch
import torch.nn.functional as F
from base import legacy
from test_nseries import FakeEncoder
from nmodel import NModel
from evidence import Evidence
from engine import optimize
from variants import X_CONFIGS


def main():
    from types import SimpleNamespace
    torch.manual_seed(79)
    a = SimpleNamespace(seed=42, precision="fp32", microbatch_size=1, queries=16,
                        probe_every=1, delta=.1, kd=1., bce=1., space=1., purity=.75)
    im = torch.rand(3, 392, 400)*255
    y = torch.arange(392)[:, None].expand(-1, 400)//48
    b = legacy.train_collate([(im, y, "toy384", "")], size=384, classes=35, ignore=255,
                             seed=42, epoch=0, alignment=True)
    t = F.normalize(torch.randn(35, 1024), dim=-1)
    results = {}
    for arm in ("K1", "E04", "E00-L", "E01-G", "E02-P", "E04-K1", *X_CONFIGS):
        encoder = FakeEncoder(dim=1024)
        model = NModel(encoder, "N00", 384, 64) if arm == "K1" else Evidence(encoder, arm, 384, 64)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        traces = [optimize(model, b, t, 255, t if arm in ("K1", "E04-K1") else None, a, opt, torch.device("cpu"), i)
                  for i in range(2)]
        assert encoder.calls == 4
        if arm == "K1":
            assert traces[0]["abs_error"] < 1e-5
            assert all(group["weighted_kd_norm"] > 0 for group in traces[1]["gradients"].values())
        elif arm in ("E04", "E04-K1"):
            assert 0 < traces[1]["spatial_coverage"] <= 1
            if arm == "E04-K1":
                assert traces[1]["weighted_kd"] > 0 and traces[1]["weighted_space"] > 0
        assert traces[1]["preclip_norm"] > 0
        results[arm] = {"trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "steps":traces}
    print(json.dumps({"backend":str(torch.__version__), "encoder":"synthetic", "results":results},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
