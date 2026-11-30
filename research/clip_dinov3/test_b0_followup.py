"""Synthetic regressions for the three inference follow-up controls."""
from collections import Counter
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from combination_core import CombinationCore, Config
from followup_metrics import LabeledImage, per_class
from followup_semantic import (
    Competition, build_competitions, build_recovery_candidates, clip_with_clear_readout,
    expand_grid, prepare_recovery_writes, recover_prediction, rerank_predictions,
)
from followup_views import VIEW_MODES, b0_scores, predict_views, sample_window_tokens, windows
from run_b0_followup import SemanticExperiment, extract_semantics


class ClipBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(8)
        self.attn = nn.MultiheadAttention(8, 2)

    def forward(self, features):
        x = self.ln_1(features)
        return features + self.attn(x, x, x, need_weights=False)[0]


class SmallB0(nn.Module):
    """Tiny frozen encoders with the real B0 fusion head."""
    size = 32

    def __init__(self):
        super().__init__()
        self.clip = nn.Module()
        self.clip.logit_scale = nn.Parameter(torch.tensor(4.))
        self.clip.visual = nn.Module()
        self.clip.visual.transformer = SimpleNamespace(resblocks=nn.Sequential(ClipBlock()))
        self.clip.visual.proj = nn.Parameter(torch.eye(8))
        self.clip.visual.ln_post = nn.LayerNorm(8)
        self.core = CombinationCore(Config(variant="B0"), 2, 8, 3)
        # The production head starts CLIP-only; these fixed weights test both towers.
        with torch.no_grad():
            for parameter in self.core.parameters():
                parameter.copy_(torch.randn_like(parameter) * .15)

    def resize_rgb(self, image):
        return F.interpolate(image.float(), (2, 2), mode="bilinear", align_corners=False)

    def clip_tokens(self, rgb):
        patch = rgb.flatten(2).transpose(1, 2)
        patch = torch.cat((patch, patch.square(), patch[:, :, :2] + 1), dim=-1)
        features = torch.cat((patch.mean(1, keepdim=True), patch), dim=1)
        visual = self.clip.visual
        x = visual.transformer.resblocks(features.transpose(0, 1)).transpose(0, 1)
        return visual.ln_post(x) @ visual.proj

    def dino_tokens(self, rgb):
        return rgb.flip(1).flatten(2).transpose(1, 2)

    def forward(self, image, text):
        rgb = self.resize_rgb(image)
        logits = b0_scores(self, self.clip_tokens(rgb)[:, 1:], self.dino_tokens(rgb), text, image.shape[-2:])
        return {"logits": logits}

    def text_features(self, names, prompts):
        weights = torch.arange(1., 9.)
        return torch.stack([F.normalize((sum(ord(c) for c in name) % 13 + weights).sin(), dim=0)
                            for name in names])


class TestB0Followup(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.model = SmallB0().eval()

    def test_window_coordinates_are_native_pixel_centers(self):
        grid = (4, 6)
        yy = (torch.arange(4.) + .5) * (16 / 4)
        xx = (torch.arange(6.) + .5) * (24 / 6)
        y, x = torch.meshgrid(yy, xx, indexing="ij")
        tokens = torch.stack((y, x), dim=-1).reshape(1, -1, 2)
        crop = (2, 3, 13, 21)
        actual = sample_window_tokens(tokens, grid, (16, 24), crop).reshape(*grid, 2)
        ey, ex = torch.meshgrid(2 + (torch.arange(4.) + .5) * 11 / 4,
                                3 + (torch.arange(6.) + .5) * 18 / 6, indexing="ij")
        torch.testing.assert_close(actual, torch.stack((ey, ex), dim=-1))
        assert sample_window_tokens(tokens, grid, (16, 24), (0, 0, 16, 24)) is tokens
        assert windows((3, 11), 6, 3) == [(0, 0, 3, 6), (0, 3, 3, 9), (0, 5, 3, 11)]


    def test_view_endpoints_match_direct_head_and_independent_window_loop(self):
        model = self.model
        image = torch.rand(1, 3, 10, 10)
        text = F.normalize(torch.rand(3, 8), dim=-1)
        expected = model(image, text)["logits"]
        scores = torch.zeros_like(expected)
        counts = torch.zeros(10, 10)
        for y in (0, 2, 4):
            for x in (0, 2, 4):
                crop = (..., slice(y, y + 6), slice(x, x + 6))
                scores[crop] += model(image[crop], text)["logits"]
                counts[crop] += 1
        for mode, counts_expected in zip(VIEW_MODES, ((1, 1), (1, 9), (9, 1), (9, 9))):
            result, counts_actual = predict_views(model, image, text, mode, 6, 2)
            assert counts_actual == dict(zip(("clip", "dino"), counts_expected))
            if mode == "whole":
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
            elif mode == "sliding":
                torch.testing.assert_close(result, scores / counts, rtol=0, atol=0)
            small, _ = predict_views(model, image, text, mode, 11, 2)
            torch.testing.assert_close(small, expected, rtol=0, atol=0)


    def test_clear_readout_keeps_native_b0_logits_and_exposes_normalized_tokens(self):
        model = self.model
        image = torch.rand(1, 3, 13, 7)
        text = F.normalize(torch.rand(3, 8), dim=-1)
        rgb = model.resize_rgb(image)
        with torch.inference_mode():
            native, clear = clip_with_clear_readout(model, rgb)
            torch.testing.assert_close(native, model.clip_tokens(rgb)[:, 1:])
            torch.testing.assert_close(clear.norm(dim=-1), torch.ones_like(clear[:, :, 0]))
            assert len(model.clip.visual.transformer.resblocks[-1]._forward_pre_hooks) == 0
            _, dense, _, _, _ = extract_semantics(model, image, text)
            np.testing.assert_array_equal(dense, model(image, text)["logits"][0].permute(1, 2, 0))


    def test_rerank_controls_share_writes_and_only_change_the_named_evidence(self):
        dense = np.zeros((2, 3, 3), dtype=np.float32)
        dense[..., 0] = .1
        dense[1, 0, 2] = .5
        clear = np.array([[[1., 0.], [-1., 0.]]])
        masks = np.array([[True, True]])
        owners = np.array([[0, -1]])
        group = Competition((0, 0), masks, (0, 1))
        descriptions = np.array([[0., 0.], [1., 0.], [0., 0.]])
        pairs = {(0, 1): np.array([1., 0.]), (1, 0): np.array([-1., 0.])}
        predictions, locations = rerank_predictions(dense, clear, owners, [group], descriptions, pairs, 1.)
        assert (locations >= 0).sum() == 1
        assert predictions["point_fixed"][0, 0] == 1
        assert predictions["region_fixed"][0, 0] == predictions["point_competitive"][0, 0] == 0
        for prediction in predictions.values():
            np.testing.assert_array_equal(prediction[locations < 0], dense.argmax(-1)[locations < 0])


    def test_recovery_candidates_are_shared_and_ignored_pixels_do_not_count(self):
        baseline = np.repeat([[[.4, .2, .0]]], 4, axis=0).reshape(2, 2, 3)
        semantic = np.array([[[.1, .2, .45], [.3, .2, .7]], [[.1, .0, .1], [.1, .0, .15]]])
        dino = np.array([[[0., 1.], [1., 0.]], [[0., 1.], [0., 1.]]])
        proposals = build_recovery_candidates(semantic, baseline, dino, 2, 1, .9, 1, .1)
        assert len(proposals) == 1
        assert proposals[0].has_outer_ring
        assert proposals[0].category == 2
        assert proposals[0].concentration > 0
        shape = (3, 5)
        prepared = prepare_recovery_writes(proposals, shape)
        mask = np.zeros(shape, dtype=bool)
        mask[prepared[0].bounds] = prepared[0].mask
        np.testing.assert_array_equal(mask, expand_grid(proposals[0].support, shape))
        base = np.zeros(shape, dtype=int)
        raw, _ = recover_prediction(base, prepared, "raw", .8)
        accepted, owners = recover_prediction(base, prepared, "inside_outside", .8)
        np.testing.assert_array_equal(raw, base)
        np.testing.assert_array_equal(accepted == 2, mask)

        truth = base.copy()
        truth[mask] = 255
        truth[0, -1] = 2
        labeled = LabeledImage(truth, 255, base)
        counts = Counter()
        labeled.changes(accepted, counts, per_class(["A", "B", "C"]), ["A", "B", "C"], owners)
        assert counts["recovered_objects"] == 1
        assert counts["new_wrong_pixels"] == 0
        assert counts["scored_regions"] == 1


    def test_semantic_report_contains_frozen_controls_and_serializes(self):
        model = self.model
        categories = ["tennis court", "basketball court", "plane"]
        spec = Path(__file__).with_name("followup_prompts.json")
        image = torch.rand(1, 3, 5, 7)
        target = np.resize(np.array([0, 1, 2, 255]), (5, 7))
        text = model.text_features(categories, ("{}",))
        with torch.inference_mode():
            recover = SimpleNamespace(mode="recover", topk=2, radius=1, affinity=.65, peaks=3,
                                      proposal_floor=-1., thresholds=[-1., 0., 1.], fp_budgets=[0., 10.])
            experiment = SemanticExperiment(recover, model, text, categories, categories[:2], 255)
            experiment.observe(model, image, text, target)
            report = experiment.report()
            assert report["diagnostics"]["valid_pixels"] == 27
            assert len(report["curves"]) == 3
            json.dumps(report, allow_nan=False)

            categories = list(json.loads(spec.read_text())["ordinary"])
            text = model.text_features(categories, ("{}",))
            rerank = SimpleNamespace(mode="rerank", topk=3, radius=1, affinity=.65, max_regions=4,
                                     margin=2., weight=.25, descriptions=spec)
            experiment = SemanticExperiment(rerank, model, text, categories, categories[:2], 255)
            experiment.observe(model, image, text, target)
            report = experiment.report()
            assert len(report["arms"]) == 4
            assert all(sum(map(sum, arm["confusion"])) == 27 for arm in report["arms"].values())
            json.dumps(report, allow_nan=False)


    def test_competition_freezes_reproducible_candidates_and_disjoint_owners(self):
        baseline = np.array([[[.30, .29, .10], [.30, .20, .10]], [[.25, .26, .10], [.10, .27, .26]]])
        dino = np.ones((2, 2, 1))
        owners, groups = build_competitions(baseline, dino, topk=2, margin=.02, radius=1,
                                            affinity=.8, max_regions=4)
        assert len(groups) == 2
        assert owners[0, 1] == -1
        for index, group in enumerate(groups):
            assert owners[group.center] == index
            assert group.candidates[0] == baseline[group.center].argmax()
