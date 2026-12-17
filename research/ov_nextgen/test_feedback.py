"""Scientific regression checks for the paired controls and region evaluation."""
import unittest

import torch

from base import legacy
from detail_metrics import MarginAudit, PAIR_BOUND, anchor_evidence
from regions import Regions
from toy_edges import examples


class FeedbackTests(unittest.TestCase):
    def test_tight_centering_bound(self):
        u = torch.full((16,), -1.)
        u[0] = 1.
        self.assertEqual(float((2*(u-u.mean())).max()), PAIR_BOUND)

    def test_no_convex_positive_in_frozen_stripes_and_rings(self):
        for data in (examples(987655, 32, thin=True), examples(271828, 32, ring=True)):
            self.assertTrue((data[1][..., 1] < 0).all())
            self.assertTrue((data[2] >= .5).any())

    def test_common_competitor_and_border(self):
        counts = {}
        y = torch.zeros(1, 16, 16, dtype=torch.long)
        y[:, :4] = 255
        anchor_evidence(counts, dict(grid=(1, 1), score=torch.tensor([[[-8., -4.]]])), y, 255)
        self.assertEqual(counts["0"], dict(sites=12, top1_or_tie=0, dominated=12, dominated_gt_3_75=12))

    def test_no_winning_anchor_but_correct_mixture(self):
        # Class zero loses both anchors to DIFFERENT rivals. A 50:50 mixture wins.
        z = torch.tensor([[[1., 1.5, 0.], [1., 0., 1.5]]])
        counts = {}
        anchor_evidence(counts, dict(grid=(1, 2), score=z), torch.zeros(1, 16, 32).long(), 255)
        self.assertEqual(counts["0"]["dominated"], 0)
        self.assertEqual(counts["0"]["top1_or_tie"], 0)
        self.assertEqual(z.mean(1).argmax(1).item(), 0)

    def test_fixed_harmed_tie_and_ignore(self):
        a = torch.tensor([[.5, 0., -1.], [1., 0., -1.], [0., 0., -1.],
                          [4., 0., -1.], [2., 0., -1.]]).T[None, :, None]
        b = a.clone()
        b[:, 1, :, :3] += 1.5
        y = torch.tensor([[[1, 0, 2, 1, 255]]])
        meter = MarginAudit()
        meter.add(a, b, y, 255)
        row = meter.result()["total"]
        self.assertEqual([row[k] for k in ("valid", "fixed", "broken", "wrong_to_other_wrong",
                                           "net_correct", "wrong_gt_gap_gt_bound")], [4, 1, 1, 1, 0, 1])
        self.assertEqual(meter.result()["by_margin"]["tie"]["valid"], 1)
        other = MarginAudit()
        for i in range(5):
            other.add(a[..., i:i+1], b[..., i:i+1], y[..., i:i+1], 255)
        self.assertEqual(meter.result(), other.result())

    def test_native_components_and_verified_alarms(self):
        meter = Regions(["a", "b", "c"], {"s": ["c"]}, 2)
        y = torch.tensor([[0, 0, 255], [1, 1, 0]])
        p = torch.tensor([[0, 2, 2], [1, 1, 2]])
        meter.add(y, p, 255, "s")
        row = meter.result()["components"]["per_class"]["a"]["lt256"]
        self.assertEqual(row["components"], 2)
        self.assertEqual(row["missed"], 1)
        self.assertEqual(row["component_mean_recall"], .25)
        self.assertEqual(row["pixel_recall"], 1/3)
        self.assertEqual(meter.result()["joint_absence"]["pooled"]["pixel_fpr"], .4)
        with self.assertRaises(ValueError):
            meter.add(p, y, 255, "s")

    def test_size_boundaries_and_empty(self):
        meter = Regions(["a", "b"])
        for side in (15, 16, 32):
            y = torch.zeros(1, side*side).long()
            meter.add(y, y, 255, str(side))
        meter.add(y+255, y, 255, "empty")
        for row in meter.result()["components"]["pooled"].values():
            self.assertEqual(row["components"], 1)
            self.assertEqual(row["pixel_recall"], 1.)
