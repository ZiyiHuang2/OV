"""CPU tests with the existing M-series dummy encoder. No external checkpoints."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from grid_phase import GridPhaseA04, local_detail, registration, render, translate
from run_phase import regions, verify_sources
from test_mseries import encoder
from next_model import NextModel
from text_bank import build_text_bank


class GridPhaseTest(unittest.TestCase):
    def test_normalization_removes_only_block_offsets(self):
        x = torch.randn(2, 3, 8, 12)
        offsets = torch.randn(2, 3, 2, 3).repeat_interleave(4, 2).repeat_interleave(4, 3)
        d = local_detail(x)
        torch.testing.assert_close(local_detail(x + offsets), d)
        torch.testing.assert_close(F.avg_pool2d(d.exp(), 4), torch.ones(2, 3, 2, 3))

    def test_registration_and_lost_strip(self):
        im = torch.zeros(1, 1, 384, 384)
        im[0, 0, 23, 177] = 1
        im[0, 0, -1, -1] = 2
        for s in (4, 8, 12, 16):
            moved = translate(im, s)
            self.assertEqual(moved[..., :s, :].sum().item(), 0)
            grid, valid = registration((384, 384), s, im.device)
            self.assertEqual(int(valid.sum()), (384-s)**2)
            result = render(moved, (384, 384), grid)
            torch.testing.assert_close(result[..., valid], im[..., valid], atol=3e-5, rtol=0)

    def test_rectangular_native_coordinates(self):
        size = (97, 151)
        y, x = [(torch.arange(n)+.5)/n for n in size]
        s = 8
        grid, _ = registration(size, s, x.device)
        for n in (24, 96):
            axis = (torch.arange(n)+.5)/n - s/384
            ramp = (2*axis[:, None]+axis)[None, None]
            expected = 2*y[:, None] + x
            actual = render(ramp, size, grid)[0, 0]
            torch.testing.assert_close(actual[10:-10, 15:-15], expected[10:-10, 15:-15])

    @torch.inference_mode()
    def test_original_forward_and_fusion(self):
        torch.manual_seed(10)
        enc = encoder()
        g, c = [NextModel(enc, "A04-P10", rank=16).eval() for _ in range(2)]
        g.head.legacy.decoder.out.weight.normal_()
        image = torch.randint(256, (1, 3, 91, 137), dtype=torch.uint8)
        bank = build_text_bank(enc, ["road", "building", "tree"])
        captured = []
        handle = g.head.legacy.decoder.register_forward_hook(lambda m, a, out: captured.append(out))
        coarse = [model(image, bank)["coarse_logits"] for model in (g, c)]
        handle.remove()
        net = GridPhaseA04(g, c)
        self.assertNotIn(c.head.legacy.decoder, net.modules())
        logits = dict(net.readouts(image, bank))
        size = image.shape[-2:]
        base = .5 * sum(render(v, size, None) for v in coarse)
        ref = base + render(local_detail(captured[0]), size, None)
        torch.testing.assert_close(logits["local_0"], ref, rtol=0, atol=0)
        torch.testing.assert_close(logits["mean_detail"][..., -1, -1], ref[..., -1, -1])
        pairs = dict(net.readouts(image, bank, pairs_only=True))
        for name, prediction in pairs.items():
            torch.testing.assert_close(prediction, logits[name], rtol=0, atol=0)
        torch.testing.assert_close(net(image, bank)["logits"], logits["pair_all_8"], rtol=0, atol=0)
        calls = []
        hook = net.g.decoder.register_forward_hook(lambda *args: calls.append(1))
        coarse_only = net(image, bank, coarse_only=True)["logits"]
        hook.remove()
        self.assertFalse(calls)
        torch.testing.assert_close(coarse_only, logits["pair_base_8"], rtol=0, atol=0)
        torch.testing.assert_close(logits["pair_all_8"][..., -1, -1], ref[..., -1, -1])
        mean = .5 * (logits["local_0"] + logits["local_8"])
        torch.testing.assert_close(logits["pair_all_8"][..., :80, :120], mean[..., :80, :120])
        direct = sum(logits[f"local_{s}"] for s in (0, 4, 8, 12)) / 4
        torch.testing.assert_close(logits["mean_all"][..., :80, :120], direct[..., :80, :120])

    def test_ignore_is_not_a_class_boundary(self):
        gt = np.zeros((80, 120), dtype=int)
        gt[:, 60:] = 255
        self.assertFalse(regions(gt, 255)["edge"].any())
        gt[:, :40] = 1
        zones = regions(gt, 255)
        self.assertTrue(zones["edge"][40, 40])
        self.assertFalse(zones["center"][0].any())
        self.assertFalse(zones["full"][:, 60:].any())

    def test_reject_unreviewed_source_change(self):
        with self.assertRaises(ValueError):
            verify_sources({"next": {"next_core.py": "x"}}, {"next": {"next_core.py": "y"}})


if __name__ == "__main__":
    unittest.main()
