"""Opt-in synthetic large-map stress run. Execute as a script on Linux."""
import json
import time

import torch
from torch.nn.functional import normalize

from test_next import NModel, FakeEncoder, cfg, trace


@torch.no_grad()
def main():
    import resource
    torch.manual_seed(42)
    t0 = time.perf_counter()
    model = NModel(FakeEncoder(), "N03", 64, 8).eval()
    model.head.decoder.out.weight.normal_(0, .02)
    model.cross.out.weight.normal_(0, .02)
    image = torch.rand(1, 3, 2048, 2048)*255
    words = normalize(torch.randn(18, 32), dim=-1)
    args = cfg()
    args.host_maps = True
    maps = trace(model, image, words[:15], words, args)
    assert len(maps) == 7 and all(z.shape[-2:] == (2048, 2048) for z in maps.values())
    for z in maps.values():
        for chunk in z.split(1, dim=1):
            assert torch.isfinite(chunk).all()
    gap = max(float((maps["blocked"][:, i]-maps["final"][:, i]).abs().max()) for i in range(15))
    assert gap < 2e-4
    print(json.dumps(dict(device="CPU", encoder="synthetic", model="N03", input_size=64,
        image_size=list(image.shape), old_classes=15, extra_classes=3, mode=args.mode,
        host_maps=True, stage_maps=len(maps), forward_views=model.encoder.calls,
        rss_peak_mib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        blocked_max_abs=gap, seconds=time.perf_counter()-t0), indent=2))


if __name__ == "__main__":
    main()
