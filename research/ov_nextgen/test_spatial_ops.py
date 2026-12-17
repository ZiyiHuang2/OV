"""Reference checks on nonsquare grids, nontrivial gradients and post-update predictions."""
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F
from test_next import FakeEncoder, CPU, batch, cfg, optimize, Evidence, manifest
from evidence import neighborhood, propagate, geometric_weights
from spatial_ops import bounded_sample, compare_neighbors, DetailResidual
from variants import X_CONFIGS
from intervene import intervene
from support_probe import source, synthetic


class XTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(121)
        self.image = torch.rand(2, 3, 48, 80)*255
        self.text = F.normalize(torch.randn(7, 32), dim=-1)

    def test_shared_initial_kernel_logits_and_edges(self):
        enc = FakeEncoder()
        ref = None
        for name in X_CONFIGS:
            torch.manual_seed(99)
            model = Evidence(enc, name, 64, 8)
            state = model.encode(self.image, self.text)
            output = model.decode(state, self.text, (47, 81))
            weights = state["weights"]
            valid = F.interpolate(neighborhood(torch.ones(1, 1, 4, 4))[:, 0], scale_factor=4)
            prior = geometric_weights(model.head["space"].phase, valid)
            torch.testing.assert_close(weights, prior.expand_as(weights), atol=2e-7, rtol=1e-6)
            self.assertEqual(float((weights.detach()*(1-valid)).abs().max()), 0.)
            if ref is None:
                ref = output.detach()
            torch.testing.assert_close(output, ref, atol=3e-6, rtol=1e-6)

    def test_point_matches_grid_sample_and_derivative(self):
        h, w = 3, 5
        phase = (torch.arange(4)+.5)/2-1
        phase = torch.stack(torch.meshgrid(phase, phase, indexing="ij"))
        valid = F.interpolate(neighborhood(torch.ones(1, 1, h, w))[:, 0], scale_factor=4)
        d = (torch.rand(2, 2, 4*h, 4*w)-.5).requires_grad_()
        z = torch.randn(2, 5, h, w, requires_grad=True)
        weights = bounded_sample(phase, valid, d)
        out = propagate(z, weights)
        yy, xx = torch.meshgrid((torch.arange(4*h)+.5)/4, (torch.arange(4*w)+.5)/4, indexing="ij")
        grid = torch.stack((2*(xx+d[:, 1])/w-1, 2*(yy+d[:, 0])/h-1), dim=-1)
        pt = F.grid_sample(z, grid, padding_mode="border", align_corners=False)
        uni = (valid/valid.sum(1, keepdim=True)).expand(2, -1, -1, -1)
        ref = .95*pt+.05*propagate(z, uni)
        torch.testing.assert_close(out, ref, atol=3e-6, rtol=1e-5)
        multiplier = torch.randn_like(out)
        grad = lambda x: torch.autograd.grad((x*multiplier).sum(), (d, z))
        torch.testing.assert_close(grad(out), grad(ref), atol=8e-6, rtol=1e-5)

    def test_neighbor_order_and_gradients(self):
        q = torch.randn(2, 6, 8, 12, requires_grad=True)
        k = torch.randn(2, 6, 2, 3, requires_grad=True)
        padded = F.pad(k, (1, 1, 1, 1))
        refs = []
        for y in range(3):
            for x in range(3):
                key = F.interpolate(padded[:, :, y:y+2, x:x+3], scale_factor=4)
                refs.append((q*key).sum(1))
        ref = torch.stack(refs, 1)
        score = compare_neighbors(q, k)
        torch.testing.assert_close(score, ref)
        torch.testing.assert_close(torch.autograd.grad(score.mean(), (q, k)),
                                   torch.autograd.grad(ref.mean(), (q, k)))

    def test_detail_symmetry_and_bound(self):
        for magnitude in (False, True):
            op = DetailResidual(32, magnitude=magnitude)
            with torch.no_grad():
                op.text.weight.normal_(0, .3)
            a, b = [op(rgb, self.text, (3, 5)) for rgb in (self.image, 255-self.image)]
            self.assertLess(float(a.detach().abs().max()), 2.)
            self.assertGreater(float(a.detach().std()), .001)
            self.assertLess(float(F.avg_pool2d(a.detach(), 4).abs().max()), 1e-6)
            if magnitude:
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            else:
                self.assertGreater(float((a-b).detach().abs().mean()), .001)

    def test_nonzero_updates_independence_and_ablation(self):
        data = batch(2)
        for name in X_CONFIGS:
            model = Evidence(FakeEncoder(), name, 64, 8)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for step in range(3):
                record = optimize(model, data, self.text, 255, None, cfg(), opt, CPU, step)
            for k, v in record["layer_grad_l2"].items():
                self.assertGreater(v, 0, (name, k))
            model.eval()
            with torch.no_grad():
                def prediction(t):
                    state = model.encode(self.image, t)
                    return model.decode(state, t, (48, 80))
                z = prediction(self.text)
                torch.testing.assert_close(z[:, [4, 1, 3]], prediction(self.text[[4, 1, 3]]),
                                           atol=3e-6, rtol=2e-5)
                for check in ["prior-only", "flat-rgb"]+(["no-detail"] if model.config.detail else []):
                    with intervene(model, name, check):
                        self.assertGreater(float((prediction(self.text)-z).abs().max()), 0)
                    torch.testing.assert_close(z, prediction(self.text), atol=0, rtol=0)

    def test_no_new_extrema_without_detail(self):
        for name in X_CONFIGS:
            model = Evidence(FakeEncoder(), name, 64, 8)
            with torch.no_grad():
                for p in model.head["space"].parameters():
                    p.normal_(0, .04)
                if model.config.detail:
                    model.head["detail"].text.weight.normal_(0, .3)
                s = model.encode(self.image, self.text)
                output = model.decode(s, self.text, (16, 16), score=torch.zeros_like(s["score"]))
                if model.config.detail:
                    self.assertGreater(float(output.max()), 0)
                    self.assertLess(float(output.min()), 0)
                else:
                    self.assertEqual(float(output.abs().max()), 0)

    def test_gt_band_ignores_unknown_edges(self):
        from query_eval import boundary_band
        y = torch.tensor([[0, 0, 0, 1, 1, 1, 255, 0]])
        self.assertEqual(boundary_band(y, y != 255)[0].tolist(),
                         [False, True, True, True, True, False, False, False])
        self.assertFalse(boundary_band(y, y == 0).any())

    def test_geometry_on_synthetic_and_source(self):
        cases = synthetic(.75)
        self.assertEqual(cases["block_10px"]["supported"], 0)
        self.assertEqual(cases["aligned_edge"]["supported_mean"], 1.)
        with tempfile.TemporaryDirectory() as d:
            rows = source(manifest(Path(d), "src", 2, 1), 2, 42, .75)
            for view in ("global", "local"):
                for stats in rows[view].values():
                    self.assertLessEqual(stats["informative"], stats["supported"])
                    self.assertLessEqual(stats["max_mass_point"], stats["max_mass_flexible"]+.001)
