"""Factor isolation, exact operator references, negative controls and gradients."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from test_next import CPU, NModel, Evidence, FakeEncoder, cfg, batch, pair, optimize
from core import TextToVisual, unit
from base import bank, hashes
from evidence import propagate, resize, match_loss, independent_sum, neighborhood
from intervene import intervene
from variants import EvidenceConfig


class Design(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_attention_matches_explicit_cosine(self):
        # Materialize B,N,K,D only in the test to check the low-rank identity.
        layer = TextToVisual(16, 4, chunk=2)
        with torch.no_grad():
            layer.up.weight.normal_(0, .1)
        v, t = unit(torch.randn(2, 6, 16)), unit(torch.randn(2, 5, 16))
        actual = layer(v, t, (2, 3))
        expected = []
        for i in range(6):
            ids = [j for j in range(6) if abs(i%3-j%3) <= 1 and abs(i//3-j//3) <= 1]
            q = unit(unit(layer.qv(v[:, i]))[:, None]+unit(layer.qt(t)))
            k = unit(layer.k(v[:, ids]))
            a = (6*(q @ k.transpose(1, 2))).softmax(-1)
            h = (a @ layer.val(v[:, ids])) * layer.channel(t).sigmoid()
            expected.append((unit(v[:, i, None]+layer.up(h))*t).sum(-1))
        reference = torch.stack(expected, 1)
        torch.testing.assert_close(actual, reference)
        for grad, ref in zip(torch.autograd.grad(actual.square().sum(), tuple(layer.parameters())),
                             torch.autograd.grad(reference.square().sum(), tuple(layer.parameters()))):
            torch.testing.assert_close(grad, ref, rtol=1e-4, atol=1e-5)

    def test_anchor_mixing_vs_resize(self):
        z = torch.tensor([[[-4.], [0.]]])
        w = torch.zeros(1, 9, 4, 8)
        w[:, 4] = 1
        models = [Evidence(FakeEncoder(), a, 64, 8) for a in ("E01", "E02-P", "E02")]
        def decode(size):
            return [m.decode(dict(weights=w, score=z, grid=(1, 2)), z, size) for m in models]
        first, mid, end = decode((16, 32))
        torch.testing.assert_close(first, mid)
        self.assertGreater(float((mid.sigmoid()-end.sigmoid()).abs().max()), .13)
        w[:, :, :, :4] = 0
        w[:, 4:6, :, :4] = .5
        first, mid, end = decode((4, 8))
        torch.testing.assert_close(mid, end)
        self.assertGreater(float((first.sigmoid()-mid.sigmoid()).abs().max()), .13)

    def test_geometric_prior_and_edges(self):
        model = Evidence(FakeEncoder(), "E01-G", 64, 8)
        space = model.head["space"]
        torch.nn.init.zeros_(space.mix[-1].weight)
        torch.nn.init.zeros_(space.mix[-1].bias)
        for h, w in [(1, 1), (2, 3), (5, 4)]:
            z = torch.randn(2, 3, h, w)
            layers = (torch.randn(2, h*w, 32),)*4
            weights = space(torch.rand(2, 3, 32, 32)*255, layers, (h, w))
            ones = neighborhood(torch.ones(1, 1, h, w))[:, 0]
            uniform = F.interpolate(ones/ones.sum(1, keepdim=True), scale_factor=4)
            expected = .95*resize(z, (4*h, 4*w))+.05*propagate(z, uniform.expand(2, -1, -1, -1))
            torch.testing.assert_close(propagate(z, weights), expected, atol=1e-6, rtol=1e-5)
            self.assertTrue((weights*(uniform == 0) == 0).all())

    def test_full_coverage_zero_learning_signal(self):
        scores = torch.randn(1, 9, 8, 8, requires_grad=True)
        valid = F.interpolate(neighborhood(torch.ones(1, 1, 2, 2))[:, 0], scale_factor=4)
        weights = scores.masked_fill(valid == 0, -torch.inf).softmax(1)
        mass = torch.tensor([[[1., 0.]]*4])
        y = torch.zeros(1, 32, 32, dtype=torch.long)
        table = {}
        loss, cov = match_loss(weights, mass, y, (2, 2), 255, .75, table, "global")
        self.assertEqual(float(cov), 1)
        self.assertEqual(table["global"]["0"]["ge1024"]["informative_sites"], 0)
        self.assertLess(float(torch.autograd.grad(loss, scores)[0].abs().max()), 1e-6)
        mass[0, 1] = torch.tensor([0., 1.])
        table = {}
        loss, _ = match_loss(weights.detach(), mass, y, (2, 2), 255, .75, table, "local")
        self.assertGreater(float(loss), 0)
        self.assertEqual(table["local"]["0"]["ge1024"]["informative_sites"], 64)

    def test_ce_shift_and_bce_bias(self):
        shift = torch.tensor(0., requires_grad=True)
        z = torch.zeros(1, 5, 2, 2)+shift
        y = torch.tensor([[[0, 1], [2, 255]]])
        ce = F.cross_entropy(z, y, ignore_index=255)
        bce = independent_sum(z, y, 255)/3
        self.assertLess(abs(float(torch.autograd.grad(ce, shift)[0])), 1e-6)
        self.assertAlmostEqual(float(torch.autograd.grad(bce, shift)[0]), .3, places=6)

    def test_spatial_loss_and_anchor_kd_coexist(self):
        b, t = batch(), pair()[2]
        m = Evidence(FakeEncoder(), "E04-K1", 64, 8)
        opt = torch.optim.AdamW(m.parameters(), lr=.001)
        for i in range(2):
            info = optimize(m, b, t, 255, t, cfg(), opt, CPU, i)
        self.assertGreater(info["weighted_space"], 0)
        self.assertGreater(info["weighted_kd"], 0)
        self.assertGreater(info["gradients"]["semantic"]["weighted_kd_norm"], 0)
        self.assertAlmostEqual(info["weighted_space"]+info["weighted_kd"], info["aux"], places=5)
        self.assertEqual(m.encoder.calls, 8)
        self.assertGreater(info["branches"]["space"]["update_l2"], 0)

    def test_optional_modules_can_be_removed_without_persistent_changes(self):
        b, t = batch(1), pair()[2]
        for arm, names in [("K1", ("no-adapter", "no-global", "no-local", "uniform-class")),
                           ("E01", ("no-adapter", "flat-structure", "flat-rgb", "no-phase"))]:
            m = NModel(FakeEncoder(), "N00", 64, 8) if arm == "K1" else Evidence(FakeEncoder(), arm, 64, 8)
            opt = torch.optim.AdamW(m.parameters(), lr=.003)
            for i in range(3):
                optimize(m, b, t, 255, t if arm == "K1" else None, cfg(), opt, CPU, i)
            m.eval()
            with torch.no_grad():
                def output():
                    return m.decode(m.encode(b["global_image"], t), t, (64, 64))
                original = output()
                for name in names:
                    with intervene(m, arm, name):
                        self.assertGreater(float((original-output()).abs().max()), 0., name)
                    torch.testing.assert_close(original, output(), rtol=0, atol=0)
                with self.assertRaises(RuntimeError):
                    with intervene(m, arm, names[-1]):
                        raise RuntimeError("simulated abort")
                torch.testing.assert_close(original, output(), rtol=0, atol=0)

    def test_parent_required_and_nested(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"a", Path(d)/"b"
            def write(path, words, held="rail"):
                path.write_text(json.dumps(dict(reviewed=True, aux=words, heldout=[held])))
            write(a, ["lake", "orchard"])
            write(b, [str(i) for i in range(128)])
            for parent in (None, a):
                with self.assertRaises(ValueError):
                    bank("K3", ["road", "sand"], b, 2, parent)
            write(b, ["lake", "orchard"]+[str(i) for i in range(126)], "wrong")
            with self.assertRaises(ValueError):
                bank("K3", ["road", "sand"], b, 2, a)

    def test_zero_initialization_then_qk_gradient(self):
        m = NModel(FakeEncoder(), "N00", 64, 8)
        b, t = batch(), pair()[2]
        opt = torch.optim.AdamW(m.parameters(), lr=.001)
        before, after = [optimize(m, b, t, 255, t, cfg(), opt, CPU, i)["layer_grad_l2"] for i in range(2)]
        for key in ("global_query", "local_query", "class_qk_0", "class_qk_1", "adapter_in"):
            self.assertEqual(before[key], 0.)
            self.assertGreater(after[key], 0.)
        self.assertGreater(before["decoder_out"], 0.)

    def test_config_and_hash_scopes(self):
        for invalid in (dict(learned=True, detach=True), dict(probability_resize=True), dict(supervise=True)):
            with self.assertRaises(ValueError):
                EvidenceConfig(**invalid)
        self.assertNotIn("preflight.py", hashes())
        self.assertIn("ke_losses.py", hashes())
        self.assertIn("intervene.py", hashes("eval"))
        self.assertNotIn("intervene.py", hashes("model"))
