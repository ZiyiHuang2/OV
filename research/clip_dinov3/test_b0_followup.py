"""Synthetic regressions for the three inference follow-up controls."""
from collections import Counter
from dataclasses import asdict
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from combination_core import CombinationCore, Config
from followup_experiment import SemanticExperiment, extract_semantics, select_under_budget
from followup_metrics import LabeledImage, per_class
from followup_protocol import check_view_metrics, load_threshold_lock, load_view_reference
from followup_semantic import (
    PROPOSAL_SOURCES, RECOVERY_RULES, Competition, RecoveryCandidate, build_competitions,
    build_recovery_candidates, clip_with_clear_readout, competition_write_owners, expand_grid,
    prepare_recovery_writes, recover_prediction, rerank_predictions,
)
from followup_views import OUTPUT_BLEND, VIEW_MODES, b0_scores, predict_views, sample_window_tokens, windows
from isaid_protocol import sample_ids_sha256
from run_b0_followup import evaluate_views, main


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

    def text_features(self, names, prompts=("{}",)):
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
        blended, counts_actual = predict_views(model, image, text, OUTPUT_BLEND, 6, 2)
        torch.testing.assert_close(blended, (expected + scores / counts) / 2)
        assert counts_actual == {"clip": 10, "dino": 10}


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
            features = extract_semantics(model, image, text, "example", include_native=True)
            np.testing.assert_array_equal(features.dense, model(image, text)["logits"][0].permute(1, 2, 0))
            torch.testing.assert_close(torch.from_numpy(features.native_scores).reshape(-1, len(text)),
                                       F.normalize(native[0], dim=-1) @ text.T)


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
        base = dense.argmax(-1)
        locations = competition_write_owners(base, owners, [group])
        predictions = rerank_predictions(dense, base, clear, locations, [group],
                                         (descriptions, descriptions * .05, pairs), 1.)
        assert (locations >= 0).sum() == 1
        assert predictions["point_fixed"][0, 0] == 1
        assert predictions["region_fixed"][0, 0] == predictions["point_competitive"][0, 0] == 0
        assert predictions["point_detailed"][0, 0] == 0
        fallback = rerank_predictions(dense, base, clear, locations, [group],
                                      (descriptions, descriptions * .05, {}), 1.)
        np.testing.assert_array_equal(fallback["point_detailed"], fallback["point_competitive"])
        for prediction in predictions.values():
            np.testing.assert_array_equal(prediction[locations < 0], dense.argmax(-1)[locations < 0])


    def test_recovery_candidates_are_shared_and_ignored_pixels_do_not_count(self):
        baseline = np.repeat([[[.4, .2, .0]]], 4, axis=0).reshape(2, 2, 3)
        semantic = np.array([[[.1, .2, .45], [.3, .2, .7]], [[.1, .0, .1], [.1, .0, .15]]])
        dino = np.array([[[0., 1.], [1., 0.]], [[0., 1.], [0., 1.]]])
        proposals = build_recovery_candidates(semantic, semantic, baseline, dino, 2, 1, .9, 1, .1)
        assert len(proposals) == 1
        assert proposals[0].has_outer_ring
        assert proposals[0].category == 2
        assert proposals[0].concentration > 0
        shape = (3, 5)
        native_topk = np.broadcast_to([0, 1], (*shape, 2))
        prepared = prepare_recovery_writes(proposals, native_topk)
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
            experiment.observe(model, image, text, target, "example")
            report = experiment.report()
            assert report["diagnostics"]["valid_pixels"] == 27
            assert set(report["curves"]) == set(PROPOSAL_SOURCES)
            for source in report["curves"].values():
                assert len(source) == 3
                for rows in source.values():
                    assert rows[0]["threshold"] is None
                    assert rows[0]["new_wrong_pixels"] == 0
            assert set(select_under_budget(report["curves"], 0.)) == set(PROPOSAL_SOURCES)
            locked = {source: {rule: None for rule in RECOVERY_RULES} for source in PROPOSAL_SOURCES}
            experiment = SemanticExperiment(recover, model, text, categories, categories[:2], 255, locked)
            experiment.observe(model, image, text, target, "example")
            assert set(experiment.report()) >= {"locked_arms", "proposal_diagnostics"}
            assert "curves" not in experiment.report()
            json.dumps(report, allow_nan=False)

            categories = list(json.loads(spec.read_text())["ordinary"])
            text = model.text_features(categories, ("{}",))
            rerank = SimpleNamespace(mode="rerank", topk=3, radius=1, affinity=.65, max_regions=4,
                                     margin=2., weight=.25, descriptions=spec)
            experiment = SemanticExperiment(rerank, model, text, categories, categories[:2], 255)
            experiment.observe(model, image, text, target, "example")
            report = experiment.report()
            assert len(report["arms"]) == 6
            assert "paired_correct_candidate_wrong_pixels" in report["baseline_errors_by_class"]["tennis court"]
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

    def test_recovery_uses_native_topk_before_resolving_overlaps(self):
        dense = np.array([[[1., .9, .8, 0.], [.1, .2, 1., 0.], [.9, .4, .8, 0.]]])
        native_topk = np.argsort(-dense, axis=-1, kind="stable")[..., :2]
        both = np.ones((1, 3), dtype=bool)
        proposals = [
            RecoveryCandidate(2, both, .8, 0., 0., True),
            RecoveryCandidate(3, both, .7, 0., 0., True),
        ]
        writes = prepare_recovery_writes(proposals, native_topk)
        prediction, owners = recover_prediction(dense.argmax(-1), writes, "raw", .1)
        np.testing.assert_array_equal(prediction, [[2, 3, 3]])
        np.testing.assert_array_equal(owners, [[0, 1, 1]])

    def test_nomination_readout_changes_anchor_and_keeps_verification_scores_fixed(self):
        baseline = np.array([[[.8, .7, 0.], [.8, .7, 0.]]])
        dino = np.array([[[1., 0.], [0., 1.]]])
        clear = np.array([[[0., 0., .9], [0., 0., .2]]])
        native = np.array([[[0., 0., .1], [0., 0., .99]]])
        args = (baseline, dino, 2, 1, .9, 1, .05)
        first, = build_recovery_candidates(clear, clear, *args)
        second, = build_recovery_candidates(native, clear, *args)
        np.testing.assert_array_equal(first.support, [[True, False]])
        np.testing.assert_array_equal(second.support, [[False, True]])
        self.assertAlmostEqual(second.original, .2)

    def test_baseline_error_coverage_excludes_already_correct_and_ignore_pixels(self):
        truth = np.array([[1, 1, 1, 1, 255, 0, 0]])
        base = np.array([[1, 0, 0, 0, 0, 0, 0]])
        spatial = np.array([[True, True, True, False, True, True, False]])
        legal = np.array([[True, True, False, False, True, True, False]])
        paired = np.array([[True, False, True, False, True, True, False]])
        labeled = LabeledImage(truth, 255, base)
        counts = per_class(["seen", "held"])
        labeled.baseline_error_coverage(spatial, legal, ["seen", "held"], counts, paired)
        self.assertEqual(counts["held"]["wrong_pixels"], 3)
        self.assertEqual(counts["held"]["correct_candidate_wrong_pixels"], 1)
        self.assertEqual(counts["held"]["paired_correct_candidate_wrong_pixels"], 0)
        self.assertEqual(counts["held"]["oracle_recoverable_objects"], 1)
        self.assertEqual(counts["seen"]["wrong_pixels"], 0)

    def test_nonfinite_semantic_and_view_predictions_stop_the_run(self):
        text = F.normalize(torch.rand(3, 8), dim=-1)
        image = torch.rand(3, 6, 6)
        with torch.inference_mode(), patch.object(self.model, "dino_tokens", return_value=torch.full((1, 4, 3), torch.nan)):
            with self.assertRaisesRegex(ValueError, "Nonfinite.*semantic-example"):
                extract_semantics(self.model, image[None], text, "semantic-example")

        class TestData(list):
            classes = ["A", "B", "C"]
            ignore_id = 255

        args = SimpleNamespace(window=4, stride=2, warmup=0, reference_tolerance=.02)
        data = TestData([(image, torch.zeros(6, 6, dtype=torch.long), "view-example")])
        with patch.object(self.model, "forward", return_value={"logits": torch.full((1, 3, 6, 6), torch.nan)}):
            with self.assertRaisesRegex(ValueError, "Nonfinite logits in whole for view-example"):
                evaluate_views(args, self.model, text, data, torch.device("cpu"), [], {})

    def test_view_reference_checks_identity_and_per_class_even_if_mean_agrees(self):
        identity = {"checkpoint": {"sha256": "checkpoint"}, "sample_ids_sha256": "samples",
                    "manifest_sha256": "manifest", "images": 2, "size": 32, "eval_classes": ["A", "B"]}
        expected = {"miou_percent": 50., "class_iou_percent": {"A": 25., "B": 75.}}
        spec = {"schema": 1, "checkpoint_sha256": "checkpoint", "sample_ids_sha256": "samples",
                "images": 2, "size": 32, "eval_classes": ["A", "B"], "window": 6, "stride": 2,
                "arms": {"whole": expected, "sliding": expected}}
        with TemporaryDirectory() as root:
            source = Path(root) / "view.json"
            source.write_text(json.dumps(spec))
            arms, digest = load_view_reference(source, identity, 6, 2)
            self.assertEqual(len(digest), 64)
            with self.assertRaisesRegex(ValueError, "sample_ids_sha256"):
                load_view_reference(source, {**identity, "sample_ids_sha256": "wrong"}, 6, 2)
        actual = {"whole": expected, "sliding": {"miou_percent": 50., "class_iou_percent": {"A": 26., "B": 74.}}}
        checks = check_view_metrics(actual, arms, .02)
        self.assertTrue(checks["whole"]["pass"])
        self.assertFalse(checks["sliding"]["pass"])

    def test_threshold_lock_rejects_overlap_and_settings_drift(self):
        thresholds = {source: dict(zip(RECOVERY_RULES, [.2, None, .5])) for source in PROPOSAL_SOURCES}
        shared = {"weights": {"clip": "frozen"}, "size": 32, "prompt": "{}"}
        dev = {**shared, "manifest_sha256": "dev", "held_classes": ["proxy"], "sample_ids": ["dev-a"],
               "images": 1, "sample_ids_sha256": sample_ids_sha256(["dev-a"])}
        target = {**shared, "manifest_sha256": "target", "held_classes": ["held"]}
        settings = {"topk": 2}
        spec = {"schema": 1, "protocol": "proxy-development", "development": dev, "recovery_settings": settings,
                "thresholds": thresholds}
        with TemporaryDirectory() as root:
            source = Path(root) / "lock.json"
            source.write_text(json.dumps(spec))
            loaded, metadata = load_threshold_lock(source, target, ["test-a"], settings)
            self.assertEqual(loaded, thresholds)
            self.assertNotIn("sample_ids", metadata["development"])
            with self.assertRaisesRegex(ValueError, "share validation samples"):
                load_threshold_lock(source, target, ["dev-a"], settings)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_threshold_lock(source, {**target, "held_classes": ["proxy"]}, ["test-a"], settings)
            with self.assertRaisesRegex(ValueError, "different recovery settings"):
                load_threshold_lock(source, target, ["test-a"], {"topk": 3})

    def test_recovery_cli_writes_and_replays_a_proxy_lock(self):
        classes = ["seen", "proxy", "target"]
        image = torch.rand(3, 6, 8)
        mask = torch.from_numpy(np.resize(np.array([0, 1, 2, 255]), (6, 8)))
        weights = {"clip": "frozen-clip", "dinov3": "frozen-dino"}

        class Dataset:
            ignore_id = 255

            def __init__(self, path, split, limit):
                self.classes = classes
                self.rows = [{"sample_id": path.stem}]

            def __len__(self):
                return 1

            def __getitem__(self, index):
                if index != 0:
                    raise IndexError(index)
                return image, mask, self.rows[0]["sample_id"]

        class LoadedB0(SmallB0):
            def __init__(self, clip_path, dino_path, size, config, train_classes):
                super().__init__()
                self.weight_hashes = weights

        run_module = ModuleType("run")
        run_module.ManifestSplit, run_module.PROMPT = Dataset, "{}"
        model_module = ModuleType("combination_model")
        model_module.CSeriesSegmenter = LoadedB0
        with TemporaryDirectory() as root, patch.dict(sys.modules, {"run": run_module, "combination_model": model_module}):
            root = Path(root)

            def run_eval(name, seen, extra):
                manifest, state = root / f"{name}.json", root / f"{name}.pt"
                output = root / name
                # The two manifests identify separate validation samples.
                manifest.write_text(json.dumps({"sample": name}))
                metadata = {"schema": 2, "config": asdict(Config("B0")), "prompt": "{}",
                            "weights": weights, "size": 32, "manifest": name, "train_classes": seen}
                torch.save({"metadata": metadata, "core": self.model.core.state_dict()}, state)
                argv = ["run_b0_followup.py", "recover", "--manifest", str(manifest), "--checkpoint", str(state),
                        "--clip-weights", "clip.pt", "--dino-weights", "dino.pt", "--device", "cpu",
                        "--output", str(output), "--topk", "2", "--proposal-floor", "-1", *extra]
                with patch.object(sys, "argv", argv), patch("builtins.print"):
                    self.assertEqual(main(), 0)
                return output, json.loads((output / "report.json").read_text())

            dev, dev_report = run_eval("dev", ["seen", "target"], ["--proxy-development-budget", "0"])
            lock = dev / dev_report["generated_threshold_lock"]
            target, target_report = run_eval("test", ["seen", "proxy"], ["--threshold-lock", str(lock)])
            self.assertEqual(target_report["held_classes"], ["target"])
            self.assertEqual(set(target_report["locked_arms"]), set(PROPOSAL_SOURCES))
            self.assertEqual(target_report["threshold_lock"]["development"]["held_classes"], ["proxy"])
            self.assertFalse((target / ".report.lock").exists())
