import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from c1_reassembly import SharedScoreReassembly, bilinear
from c1_regions import (accumulate_geometry, dino_proposals, pixel_patches,
                        pool_patch_scores, region_predictions)
from combination_core import CombinationCore, Config, norm
from followup_metrics import Confusion, LabeledImage, per_class
from run_c1_structure_region import (SCHEMA, c1_scores, evaluate_reassembly, evaluate_regions,
                                     train_reassembly)


class SyntheticC1(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core = CombinationCore(Config("C1"), 3, 4, 6, 8, 2, 2)
        self.clip = SimpleNamespace(logit_scale=torch.tensor(2.))
        self.semantic_layer = torch.nn.Linear(3, 4)
        self.dino_layer = torch.nn.Linear(3, 6)
        self.clip_guides = torch.nn.Linear(3, 8)
        with torch.no_grad():
            self.core.decoder.out.weight.normal_(std=.05)
        self.requires_grad_(False).eval()

    def extract(self, image):
        grid = (2, 3)
        patches = torch.nn.functional.adaptive_avg_pool2d(image.float(), grid).flatten(2).transpose(1, 2)
        c, d, guide = self.semantic_layer(patches), self.dino_layer(patches), self.clip_guides(patches)
        cs, ds = (guide * .5, guide), (d * .5, d)
        return c, d, cs, ds, ((cs[1], ds[1]), (cs[0], ds[0])), grid


class SyntheticSplit:
    classes = ("court", "bridge", "vehicle")
    ignore_id = 255

    def __init__(self):
        self.image = torch.randint(0, 4, (3, 9, 13), dtype=torch.uint8)
        self.truth = torch.randint(0, 3, (9, 13))
        self.truth[0] = self.ignore_id

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return self.image, self.truth, str(index)


class TestReassembly(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)

    def test_open_vocabulary_invariance_and_learning(self):
        head = SharedScoreReassembly(6)
        scores = torch.randn(2, 3, 3, 4)
        guide = torch.randn(2, 6, 3, 4)
        size = (13, 17)
        baseline = bilinear(scores, size)
        self.assertTrue(torch.equal(head(scores, guide, size), baseline))
        optimizer = torch.optim.SGD(head.parameters(), lr=.1)
        prior = head.offsets[-1].weight.detach().clone()
        head(scores, guide, size).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(head.offsets[-1].weight, prior))
        improved = head(scores, guide, size)
        self.assertFalse(torch.equal(improved, baseline))
        perm = [2, 0, 1]
        extended = torch.cat((scores[:, perm], torch.randn_like(scores)), dim=1)
        torch.testing.assert_close(head(extended, guide, size)[:, :3], improved[:, perm])
        flat = torch.ones_like(scores)
        torch.testing.assert_close(head(flat, guide, size), bilinear(flat, size))

    def test_c1_endpoint_and_coarse_bypass(self):
        model, data = SyntheticC1(), SyntheticSplit()
        image, text = data.image[None], torch.randn(3, 4)
        clip, dino, cs, ds, guides, grid = model.extract(image)
        default = model.core(clip, dino, text, model.clip.logit_scale.exp(), grid, image.shape[-2:], cs, ds, guides)
        both, _ = c1_scores(model, image, text, "both")
        self.assertTrue(torch.equal(default["logits"], both["logits"]))
        torch.testing.assert_close(both["native_scores"].flatten(2).transpose(1, 2), norm(clip) @ norm(text).T)
        with patch.object(model.core.decoder, "forward", side_effect=AssertionError("invoked native decoder")):
            coarse, _ = c1_scores(model, image, text, "coarse")
        self.assertNotIn("logits", coarse)
        self.assertTrue(torch.equal(both["coarse_logits"], coarse["coarse_logits"]))

    def test_train_save_and_paired_eval(self):
        model, data = SyntheticC1(), SyntheticSplit()
        text = torch.randn(3, 4)
        identity = {"checkpoint": {"sha256": "fixture", "train_classes": data.classes[:2]}, "protocol": "source"}
        present = {name: param.detach().clone() for name, param in model.named_parameters()}
        def fixture_loader(dataset, args, order):
            return torch.utils.data.DataLoader(dataset, batch_size=1, sampler=order)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            imports = {
                "model": SimpleNamespace(DINO_WIDTH=6),
                "run_combinations": SimpleNamespace(atomic_save=lambda path, state: torch.save(state, path),
                                                    data_order=lambda *unused: [0], loader=fixture_loader),
            }
            args = SimpleNamespace(output=output, radius=1., epochs=2, lr=.05, seed=2, limit=1,
                                   batch_size=1, head=output / "head.pt", rotations=4)
            with patch.dict(sys.modules, imports):
                result = train_reassembly(args, model, data, text, torch.device("cpu"), identity)
                self.assertEqual(result["epochs"][-1]["updates"], 1)
                state = torch.load(args.head, map_location="cpu", weights_only=True)
                self.assertEqual(state["schema"], SCHEMA)
                self.assertGreater(state["head"]["offsets.2.weight"].abs().sum().item(), 0)
                with torch.inference_mode():
                    report = evaluate_reassembly(args, model, data, text, torch.device("cpu"), identity)
                self.assertEqual(report["head_sha256"], result["head_sha256"])
                self.assertEqual(set(report["arms"]), {"bilinear", "native_decoder", "shared_reassembly"})
                bad = {**identity, "checkpoint": {"sha256": "mismatch"}}
                with self.assertRaisesRegex(ValueError, "exact C1"):
                    evaluate_reassembly(args, model, data, text, torch.device("cpu"), bad)
        for name, param in model.named_parameters():
            self.assertIsNone(param.grad)
            self.assertTrue(torch.equal(param, present[name]))


class TestRegions(unittest.TestCase):
    def test_proposals_and_decisions(self):
        features = np.array([[[1., 0.], [1., 0.], [0., 1.], [0., 1.]]])
        proposals = dino_proposals(features, (.5, .75), 5)
        np.testing.assert_array_equal(proposals, [[1, 1, 0, 0], [0, 0, 1, 1]])
        scores = np.array([[.8, .9, .1], [.7, .85, .1]])
        choices = region_predictions(proposals, scores, .5, 1)
        np.testing.assert_array_equal(choices["region_to_word"][0], [1, 1, 1, 1])
        np.testing.assert_array_equal(choices["word_to_region"][0], [1, 1, -1, -1])
        self.assertEqual(choices["word_to_region"][1], 2)
        self.assertEqual(region_predictions(proposals, scores, .5, 2)["word_to_region"][1], 4)
        self.assertEqual(region_predictions(proposals, scores, 1., 2)["word_to_region"][1], 0)

    def test_geometry_excludes_ignore_but_naming_is_label_blind(self):
        classes = ("court", "bridge")
        target = np.array([[0, 0, 255, 255, 1, 1]])
        guide_grid = (1, 3)
        patches = pixel_patches(guide_grid, target.shape)
        labeled = LabeledImage(target, 255, np.zeros_like(target))
        masks = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
        scores = np.array([[1., 0.], [0., 3.], [0., 1.]])
        region_scores = pool_patch_scores(masks, scores)
        geometry = per_class(classes)
        accumulate_geometry(labeled, masks, region_scores, patches, scores, classes, geometry)
        self.assertEqual(geometry["court"]["match_iou50"], 1)
        self.assertEqual(geometry["court"]["matched_and_correctly_named_iou50"], 0)
        self.assertEqual(geometry["court"]["oracle_correct_name"], 1)
        self.assertEqual(geometry["bridge"]["matched_and_correctly_named_iou50"], 1)

    def test_abstentions_count_as_false_negatives(self):
        metric = Confusion(("court", "bridge"), ("court",), allow_abstentions=True)
        metric.add(np.array([0, 0, 1]), np.array([0, -1, 1]))
        report = metric.report()
        self.assertEqual(report["class_iou_percent"], {"court": 50., "bridge": 100.})
        self.assertEqual(report["abstained_by_truth"], {"court": 1, "bridge": 0})

    def test_region_report_includes_matched_coverage_control(self):
        model, data = SyntheticC1(), SyntheticSplit()
        args = SimpleNamespace(thresholds=(.5, .8), proposals=4, min_score=-1., per_word_regions=2)
        identity = {"checkpoint": {"train_classes": data.classes[:2]}, "protocol": "transfer"}
        with torch.inference_mode():
            report = evaluate_regions(args, model, data, torch.randn(3, 4), torch.device("cpu"), identity)
        arms = report["arms"]
        valid = int((data.truth != data.ignore_id).sum())
        self.assertEqual(report["valid_pixels"], valid)
        self.assertIn("dense_clip", arms)
        for method in ("region_to_word", "word_to_region"):
            pure = arms[method + "_pure"]
            self.assertIsNone(pure["held_miou_percent"])
            self.assertEqual(sum(pure["abstained_by_truth"].values()) +
                             report["counts"][method + "_covered_valid_pixels"], valid)
            self.assertEqual(sum(arms[method + "_clip_overlay"]["abstained_by_truth"].values()), 0)
        self.assertEqual(report["rotations"], 1)


if __name__ == "__main__":
    unittest.main()
