"""CPU checks. Synthetic fixtures only, never used as OV accuracy."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import pilot
from base import legacy
from test_next import MockTextEncoder, manifest
from view_probe import Pair, masks_for, crop_pair, observe, trace_recoveries

CPU = torch.device("cpu")


class PilotTests(unittest.TestCase):
    def test_fixed_geometry(self):
        im = torch.arange(3*160*120).reshape(3, 160, 120)
        hi, lo, region, box = crop_pair(im, "id", 42, 64)
        self.assertEqual(tuple(lo.shape), (1, 3, 24, 32))
        self.assertTrue(torch.equal(hi[0], im[(slice(None), *region)]))
        collated = legacy.train_collate([(im, im[0], "id", "")], size=64, classes=2,
                                        ignore=255, seed=42, epoch=0, augment="none")
        self.assertTrue(torch.equal(box, collated["box"]))
        self.assertTrue(torch.equal(box, crop_pair(im, "id", 42, 64)[3]))

    def test_small_image_no_fictitious_detail(self):
        im = torch.zeros(3, 32, 48)
        hi, lo, _, _ = crop_pair(im, "id", 42, 384)
        self.assertTrue(torch.equal(hi, lo))

    def test_full_component_before_crop_and_ignore(self):
        y = torch.zeros(24, 24, dtype=torch.long)
        y[0, 0] = 255
        y[5:7, 5:7] = 1
        masks = masks_for(y, (slice(0, 8), slice(0, 8)), 255)
        self.assertEqual(int(masks["lt256"].sum()), 4)
        self.assertFalse(masks["all"][0, 0])
        self.assertEqual(int((masks["interior"] | masks["band"]).sum()), 63)

    def test_counts_and_empty(self):
        pair = Pair(["a", "b", "c"])
        truth = torch.tensor([0, 1, 0, 1, 255])
        old = torch.tensor([0, 0, 2, 0, 1])
        new = torch.tensor([2, 1, 0, 2, 2])
        pair.add(old, new, truth, truth < 0)
        self.assertIsNone(pair.result(1)["net_accuracy_pp"])
        for _ in range(2):
            pair.add(old, new, truth, truth != 255)
        out = pair.result(1)
        self.assertEqual((out["fixed"], out["broken"], out["net_accuracy_pp"]), (4, 2, 25.))
        self.assertEqual(out["accuracy_delta_image_bootstrap95_pp"], [25., 25.])

    def test_recovery_trace(self):
        y = torch.zeros(6).long()
        old = torch.tensor([1, 1, 1, 1, 0, 1])
        high = torch.tensor([0, 0, 0, 0, 0, 1])
        g = torch.tensor([0, 0, 1, 1, 0, 0])
        d = torch.tensor([0, 1, 0, 1, 0, 0])
        self.assertEqual(trace_recoveries(old, high, g, d, y, y == 0),
                         dict(native_fixed=4, retained_both=1, lost_at_decoder=1,
                              recovered_by_decoder=1, lost_both=1))

    def test_no_formal_training(self):
        self.assertEqual(len(pilot.plan("smoke")), 12)
        for stage in ("smoke", "kd", "space"):
            self.assertTrue(all(row[-1] <= 400 for row in pilot.plan(stage)))
            self.assertNotIn("K2", [r[1] for r in pilot.plan(stage)])
        self.assertEqual(len(pilot.plan("kd", "reviewed.json")), 6)
        with self.assertRaises(ValueError):
            pilot.plan("formal")

    def test_missing_inputs_never_start(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(pilot.os.environ, {}, clear=True), \
                patch.object(pilot, "pilots") as call, contextlib.redirect_stderr(io.StringIO()):
            path = Path(d)/"test"
            self.assertEqual(pilot.main(["kd", "--out", str(path)]), 2)
            self.assertFalse(call.called)
            data = json.loads((path/"environment.json").read_text())
            self.assertIn("Missing BACKBONE", data["errors"])
            self.assertIn("legacy_commit", data)
            with self.assertRaises(FileExistsError):
                pilot.main(["kd", "--out", str(path)])

    def test_observation_with_control_and_constant_input(self):
        class Data:
            classes = ["a", "b"]
            ignore = 255
            def __len__(self):
                return 3
            def __getitem__(self, i):
                h = [140, 160, 40][i]
                return torch.ones(3, h, h), torch.zeros(h, h).long(), str(i), ""
        enc = MockTextEncoder()
        model = pilot.Native(enc, 64).eval()
        text = enc.text_features(Data.classes, legacy.PROMPTS)
        r = observe(model, Data(), text, CPU, 3, 42, "fp32")
        self.assertEqual(r["degraded_images"], 2)
        self.assertEqual(r["comparisons"]["native/L_to_H"]["all"]["images"], 2)
        self.assertEqual(r["comparisons"]["native/L_to_H"]["all"]["net_accuracy_pp"], 0.)
        self.assertEqual(enc.calls, 8)

    def test_smoke_train_and_summary(self):
        import train
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = manifest(root, "smoke", 12, 1)
            flags = ["--source-name", "toy", "--source-manifest", str(src), "--device", "cpu",
                     "--precision", "fp32", "--size", "64", "--rank", "8", "--workers", "0",
                     "--batch-size", "2", "--queries", "3", "--dinov3-repo", d]
            for name in pilot.WEIGHTS:
                flags += ["--"+name, d, "--"+name+"-sha256", "1"*64]
            # Exercise launcher arguments and original training code in process at small size.
            def launch(cmd, **kwargs):
                with contextlib.redirect_stdout(kwargs["stdout"]):
                    train.main([*cmd[2:], *flags])
            check = dict(historical_counts_match=True, source=legacy.source_identity(src),
                         training_code=pilot.hashes(), weights={k:"1"*64 for k in pilot.WEIGHTS})
            args = SimpleNamespace(stage="smoke", out=root, microbatch=1, k2_vocab=None)
            with patch.object(pilot.subprocess, "run", launch), patch.object(legacy, "load_encoder",
                    lambda *args, **kw: MockTextEncoder()), contextlib.redirect_stdout(io.StringIO()):
                pilot.pilots(args, {}, check)
            summary = json.loads((root/"summary.json").read_text())
            self.assertEqual([row["arm"] for row in summary], list(pilot.SMOKE))
            self.assertTrue(all(row["step"] == 5 and not row["complete"] for row in summary))
            self.assertIn("detail.global.net_accuracy_pp", summary[-1]["signals"])

    def test_real_n00_head_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = manifest(root, "src", 2, 2)
            # Include one crop with a real sampling-density change, one without.
            from PIL import Image
            for suffix in ("", "_label"):
                path = root/f"src_val_0{suffix}.png"
                with Image.open(path) as im:
                    im.resize((600, 480), Image.Resampling.NEAREST).save(path)
            env = dict(SOURCE_NAME="toy", SOURCE_MANIFEST=str(src), DINOV3_REPO=d, BACKBONE=d, HEAD=d, BPE=d)
            args = ["train", "--arm", "N00", "--device", "cpu", "--precision", "fp32", "--epochs", "1",
                    "--rank", "8", "--batch-size", "2", "--microbatch-size", "1",
                    "--val-mode", "whole", "--workers", "0", "--output", str(root/"old")]
            for key, value in env.items():
                args += ["--"+key.lower().replace("_", "-"), value]
            for name in pilot.WEIGHTS:
                args += ["--"+name+"-sha256", "1"*64]
            def enc(*args, **kw):
                torch.manual_seed(42)
                return MockTextEncoder()
            a = legacy.parse(args)
            src_info = legacy.source_identity(src)
            check = dict(source=src_info, weights=a.hashes)
            a.output.mkdir()
            with patch.object(legacy, "load_encoder", enc), contextlib.redirect_stdout(io.StringIO()):
                legacy.train(a, CPU, src_info)
                def run(name, ck=None):
                    return pilot.observation(env, check, root/name, 2, CPU, "fp32", ck)
                native = run("native.json")
                old = run("old.json", a.output/"best.pt")
                self.assertEqual(native["comparisons"]["native/G_to_H"], old["comparisons"]["native/G_to_H"])
                self.assertIn("H/gated_to_decoded", old["comparisons"])
                self.assertEqual(old["comparisons"]["decoded/L_to_H"]["all"]["images"], 1)
                self.assertEqual(old["native_recovery_trace"]["all"]["native_fixed"],
                                 native["comparisons"]["native/L_to_H"]["all"]["fixed"])
                env["SOURCE_NAME"] = "other"
                with self.assertRaises(ValueError):
                    run("bad.json", a.output/"best.pt")


if __name__ == "__main__":
    unittest.main()
