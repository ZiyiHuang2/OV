"""Checks for the v1.1 instrumentation and controlled evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image

from test_next import CPU, FakeEncoder, NModel, Evidence, pair, cfg, batch, optimize, trace
from base import bank, verify, V1_CODE, legacy
from preflight import largest
from monitor import record_coverage
from query_eval import BinaryQueries


class Revision(unittest.TestCase):
    def test_query_scores(self):
        q = BinaryQueries(["road", "lake", "tree"], 0.5, 2)
        q.add(torch.tensor([[[0., 2., 1., 3.]], [[-1., -2., 3., -1.]], [[2., -1., -1., 2.]]]),
              torch.tensor([[0, 0, 1, 255]]), 255, "a")
        q.add(torch.ones(3, 1, 4), torch.full((1, 4), 255), 255, "b")
        report = q.result()
        r = report["per_class"]
        self.assertEqual(report["ignored_images"], 1)
        self.assertEqual(r["road"]["iou"], 2/3)
        self.assertEqual(r["road"]["recall"], 1)
        self.assertEqual(r["lake"]["precision"], 1)
        self.assertIsNone(r["tree"]["iou"])
        self.assertEqual(r["tree"]["absent_pixel_fpr"], 1/3)
        self.assertEqual(r["tree"]["false_alarm_rate"], 0)
        self.assertEqual(report["macro"]["iou"]["classes"], 2)

    def test_verified_absence(self):
        z, y = torch.ones(3, 2, 2), torch.zeros(2, 2, dtype=torch.long)
        def make(verified):
            q = BinaryQueries(["a", "b", "c"], .5, verified=verified)
            q.add(z, y, 255, "im")
            return q.result()
        r = make({"im":["c"]})
        self.assertEqual(r["micro"]["absent_pairs"], 1)
        self.assertEqual(r["micro"]["false_alarm_rate"], 1)
        for invalid in ({"im":["a"]}, {"im":["d"]}, {"bad":["c"]}):
            with self.assertRaises(ValueError):
                make(invalid)

    def test_host_trace_is_equivalent(self):
        with torch.no_grad():
            g, _, t, _ = pair()
            ext = torch.cat((t, F.normalize(torch.randn(3, 32), dim=1)))
            model = NModel(FakeEncoder(), "N03", 64, 8).eval()
            model.head.decoder.out.weight.normal_(0, .2)
            model.cross.out.weight.normal_(0, .2)
            for mode in ("whole", "whole_plus_slide"):
                a = cfg()
                a.mode = mode
                im = g[:1, :, :41, :57]
                original = trace(model, im, t, ext, a)
                a.host_maps = True
                host = trace(model, im, t, ext, a)
                torch.testing.assert_close(host, original, rtol=0, atol=0)

    def test_stress_uses_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = SimpleNamespace(root=Path(tmp), classes=["a", "b"], rows=[])
            for i, shape in enumerate(((1, 7), (4, 3), (5, 2))):
                fn = f"{i}.png"
                Image.new("RGB", shape).save(data.root/fn)
                data.rows.append(dict(sample_id=str(i), file_name=fn))
            chosen = largest(data, 2, 1, "whole_plus_slide")
            self.assertEqual([r["sample_id"] for r in data.rows], ["1", "2"])
            self.assertEqual(chosen[0]["fp32_stage_maps_only_mib"]*2**20, 12*16*4*2)

    def test_missing_spatial_gradient_can_still_update(self):
        m = Evidence(FakeEncoder(), "E04", 64, 8)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        b, t = batch(), pair()[2]
        step = lambda i: optimize(m, b, t, 255, None, cfg(), opt, CPU, i)
        first = step(0)
        self.assertGreater(first["branches"]["space"]["preclip_l2"], 0)
        for view in ("global", "local"):
            b[view+"_mass"].zero_()
        second = step(1)
        stats = second["branches"]["space"]
        self.assertEqual(second["spatial_coverage"], 0)
        self.assertEqual(stats["preclip_l2"], 0)
        self.assertEqual(stats["postclip_l2"], 0)
        self.assertGreater(stats["update_l2"], 0)

    def test_component_lost_before_supervision(self):
        y = torch.zeros(1, 32, 32, dtype=torch.long)
        y[0, 0, 0] = 1
        y[0, 2, 2] = 1
        small = F.interpolate(y[:, None].float(), (8, 8), mode="nearest-exact")[:, 0].long()
        out = {}
        record_coverage(out, "local", y, 255, small, small == 0)
        cell = out["local"]["1"]["lt256"]
        self.assertEqual(cell, dict(components=2, represented=1, sampled_sites=1, supervised_sites=0))

    def test_e00_ce(self):
        m, b, t = Evidence(FakeEncoder(), "E00", 64, 8), batch(), pair()[2]
        a = cfg()
        a.bce = 0
        with patch("ke_losses.independent_sum", side_effect=AssertionError):
            info = optimize(m, b, t, 255, None, a, torch.optim.AdamW(m.parameters()), CPU, 0)
        self.assertGreater(info["branches"]["semantic"]["update_l2"], 0)

    def test_semantic_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"v.json"
            for term in ("photovoltaic cells", "buildings"):
                path.write_text(json.dumps(dict(aux=["solar panel"], heldout=["photovoltaic cells"],
                    reviewed=True, semantic_groups={term:["solar panel"]})))
                with self.assertRaisesRegex(ValueError, "semantic overlap"):
                    bank("K2", ["buildings"], path, 1)

    def test_v1_provenance(self):
        meta = dict(schema="nextgen-ke-1", source={}, source_name="src", weights={},
                    prompts=list(legacy.PROMPTS), code=legacy.code_hashes(), next_code=V1_CODE.copy(),
                    train_limit=None, val_limit=None)
        state = dict(meta=meta, kind="eval")
        self.assertEqual(verify(state, {}, "src", {}), meta)
        meta["next_code"]["train.py"] = "changed"
        with self.assertRaises(ValueError):
            verify(state, {}, "src", {})
