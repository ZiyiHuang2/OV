"""Synthetic encoder, real heads, optimizers, masks, checkpoints and streaming eval."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
import train
from base import legacy, bank, E_ARMS, K_ARMS, sample_ids, verify
from engine import optimize
from evidence import Evidence, propagate, match_loss, independent_sum
from knowledge import paired, distill
from probes import trace, PairHist, block_new_to_old
from multiview import train_collate, infer_multiview
from nmodel import NModel
from test_nseries import FakeEncoder, pair
from test_runner import manifest
from compare import external, compare
import hashlib


class MockTextEncoder(FakeEncoder):
    def text_features(self, classes, prompts):
        vectors = []
        for name in classes:
            seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
            vectors.append(torch.randn(self.dim, generator=torch.Generator().manual_seed(seed)))
        return F.normalize(torch.stack(vectors), dim=-1).to(self.scale.device)

CPU = torch.device("cpu")
torch.set_num_threads(2)


def batch(n=3):
    torch.manual_seed(25)
    rows = []
    for i in range(n):
        image = torch.rand(3, 64, 80)*255
        mask = torch.arange(64)[:, None].expand(-1, 80)//16
        if i == 0:
            mask = mask.clone()
            mask[0:25, :] = 255
        rows.append((image, mask, str(i), ""))
    return train_collate(rows, size=64, classes=5, ignore=255, seed=42, epoch=0, alignment=True)


def cfg(micro=2):
    return SimpleNamespace(microbatch_size=micro, queries=3, seed=42, lambda_align=.1, probe_every=1, delta=.1,
                           precision="fp32", kd=10., space=1., bce=1., purity=.75,
                           fraction=.5, window=512, stride=256, mode="whole_plus_slide")


class Contract(unittest.TestCase):
    def test_review(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"v.json"
            def make(aux):
                path.write_text(json.dumps(dict(aux=aux, heldout=["rail yard"], reviewed=True)))
                return bank("K2", ["car", "road"], path, 2)
            self.assertEqual(make(["ship", "dock"])["names"], ["ship", "dock"])
            for names in (["rail-yard", "dock"], ["CAR", "dock"], ["a", "a"], ["dock"]):
                with self.assertRaises(ValueError):
                    make(names)
            samples = sample_ids(128, 16, 42, 453)
            self.assertEqual(16, len(samples.unique()))
            self.assertTrue(torch.equal(samples, sample_ids(128, 16, 42, 453)))

    def test_k0_exact_and_signal(self):
        model = NModel(FakeEncoder(), "N00", 64, 8)
        data = batch()
        text = pair()[2]
        bank_text = F.normalize(torch.randn(7, 32), dim=-1)
        g, l, states = paired(model, data, text)
        self.assertEqual(model.encoder.calls, 2)
        kd, _ = distill(model.head, states, bank_text, .1)
        self.assertLess(float(kd.detach()), 1e-10)
        self.assertEqual(model.encoder.calls, 2)
        old = model(data["global_image"], data["local_image"], text, data["box"])
        torch.testing.assert_close(l, old["fused_logits"], atol=0, rtol=0)
        twin = copy.deepcopy(model)
        opt = torch.optim.AdamW(model.head.parameters(), lr=.001)
        opt2 = torch.optim.AdamW(twin.head.parameters(), lr=.001)
        legacy.optimize_batch(twin, data, text, 255, None, cfg(), opt2, CPU)
        optimize(model, data, text, 255, None, cfg(), opt, CPU, 0)
        for p, q in zip(model.parameters(), twin.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        info = optimize(model, data, text, 255, bank_text, cfg(), opt, CPU, 1)
        for part in ("adapter", "interaction"):
            self.assertGreater(info["gradients"][part]["weighted_kd_norm"], 0.)
        _, _, states = paired(model, data, text)
        opt.zero_grad(set_to_none=True)
        distill(model.head, states, bank_text, .1)[0].backward()
        self.assertTrue(all(p.grad is None for p in model.head.decoder.parameters()))
        self.assertTrue(all(p.grad is None for p in model.head.anchor.parameters()))

    def test_microbatches(self):
        text = pair()[2]
        data = batch()
        for arm in ("K1", "E04"):
            model = NModel(FakeEncoder(), "N00", 64, 8) if arm == "K1" else Evidence(FakeEncoder(), arm, 64, 8)
            with torch.no_grad():
                (model.head.adapter if arm == "K1" else model.head["semantic"]).up[-1].weight.normal_(0, .01)
            twin = copy.deepcopy(model)
            for m, n in ((model, 3), (twin, 1)):
                optimize(m, data, text, 255, text if arm == "K1" else None, cfg(n),
                         torch.optim.SGD(m.parameters(), lr=.1), CPU, 3)
            for p, q in zip(model.parameters(), twin.parameters()):
                torch.testing.assert_close(p, q, rtol=2e-4, atol=3e-6)

    def test_propagation(self):
        v = torch.randn(2, 7, 4, 6)
        w = torch.zeros(2, 9, 16, 24)
        w[:, 4] = 1
        torch.testing.assert_close(propagate(v, w, 2), F.interpolate(v, scale_factor=4))
        w = torch.randn_like(w).softmax(1)
        ref = F.interpolate(F.unfold(v, 3, padding=1).reshape(2, 7*9, 4, 6), scale_factor=4)
        torch.testing.assert_close(propagate(v, w), (ref.reshape(2, 7, 9, 16, 24)*w[:, None]).sum(2))
        z = torch.randn(2, 5, 4, 6)
        y = torch.randint(0, 5, (2, 4, 6))
        expected = F.binary_cross_entropy_with_logits(z, F.one_hot(y, 5).permute(0, 3, 1, 2).float(), reduction="sum")/5
        torch.testing.assert_close(independent_sum(z, y, 255), expected)

    def test_e_evidence_and_gradient_split(self):
        b = batch()
        t = pair()[2]
        ext = torch.cat((t, F.normalize(torch.randn(11, 32), dim=1)))
        for arm in E_ARMS:
            model = Evidence(FakeEncoder(), arm, 64, 8)
            gl, fl, states = model.paired(b, t)
            with torch.no_grad():
                extra = model.paired(b, ext)[1]
                torch.testing.assert_close(extra[:, :5], fl, rtol=2e-5, atol=2e-5)
                perm = [4, 0, 3, 2, 1]
                torch.testing.assert_close(model.paired(b, t[perm])[1], fl[:, perm], rtol=2e-5, atol=2e-5)
            gl.square().mean().backward()
            if arm != "E00":
                w = states[0]["weights"]
                torch.testing.assert_close(w.sum(1), torch.ones_like(w[:, 0]))
                self.assertEqual(float(w[0, 0, 0, 0].detach()), 0.)
                self.assertEqual(any(p.grad is not None for p in model.head["space"].parameters()), arm != "E04")
            info = optimize(model, b, t, 255, None, cfg(), torch.optim.AdamW(model.parameters()), CPU, 0)
            if arm in ("E03", "E04"):
                self.assertGreater(info["spatial_coverage"], 0.)
                self.assertGreater(sum(float(p.grad.norm()) for p in model.head["space"].parameters()), 0.)
            self.assertTrue(torch.isfinite(fl).all())

    def test_ignore_and_missing_neighbors(self):
        data = batch()
        t = pair()[2]
        m = Evidence(FakeEncoder(), "E04", 64, 8)
        w = m.encode(data["global_image"], t)["weights"]
        loss, coverage = match_loss(w, torch.zeros_like(data["global_mass"]), data["global_label"], (4, 4), 255, .75)
        self.assertEqual((loss.item(), coverage.item()), (0, 0))
        loss.backward()
        for k in ("global_label", "local_label"):
            data[k].fill_(255)
        self.assertEqual(optimize(m, data, t, 255, None, cfg(), torch.optim.AdamW(m.parameters()), CPU, 0)["skipped"], 1)

    @torch.no_grad()
    def test_trace_and_restore(self):
        g, l, t, box = pair()
        ext = torch.cat((t, F.normalize(torch.randn(4, 32), dim=1)))
        for arm in legacy.ARMS:
            model = NModel(FakeEncoder(), arm, 64, 8)
            model.head.decoder.out.weight.normal_(0, .2)
            if model.cross is not None:
                model.cross.out.weight.normal_(0, .2)
            im = g[:1, :, :41, :57]
            out = trace(model, im, t, ext, cfg())
            torch.testing.assert_close(out["final"], infer_multiview(model, im, t), rtol=0, atol=0)
            torch.testing.assert_close(out["expanded"], infer_multiview(model, im, ext))
            torch.testing.assert_close(out["blocked"][:, :5], out["final"], atol=2e-5, rtol=2e-5)
            self.assertGreater(float((out["expanded"][:, :5]-out["final"]).abs().max()), 1e-6)
            with self.assertRaises(RuntimeError):
                with block_new_to_old(model, 5):
                    raise RuntimeError("abort")
            self.assertFalse(model.head.decoder.stages[0].mix._forward_hooks)

    def test_auc(self):
        h = PairHist(CPU)
        h.add(torch.tensor([[1., 0.], [0., 0.]]), torch.tensor([0, 0]), [0, 1])
        self.assertIsNone(h.result()["auc"])
        h.add(torch.zeros(2, 1), torch.tensor([1]), [0, 1])
        self.assertEqual(h.result()["auc"], .75)

    @torch.no_grad()
    def test_real_dimensions(self):
        t = F.normalize(torch.randn(35, 1024), dim=1)
        image = torch.randn(1, 3, 384, 384)
        for arm in ("K1", "E04"):
            enc = FakeEncoder(1024)
            if arm == "K1":
                m = NModel(enc, "N00", 384, 64)
                out = m.encode(image, t)
                self.assertEqual(out["score"].shape, (1, 576, 35))
                kd, _ = distill(m.head, (out,), t[:16], .1)
                self.assertLess(kd.item(), 1e-10)
            else:
                m = Evidence(enc, arm, 384, 64)
                out = m.encode(image, t)
                self.assertEqual(out["weights"].shape, (1, 9, 96, 96))
            self.assertEqual(m.decode(out, t, (384, 384)).shape, (1, 35, 384, 384))


class Lifecycle(unittest.TestCase):
    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = manifest(root, "src", 3, 1)
            tgt = manifest(root, "tgt", 1, 1)
            common = ["--source-manifest", str(src), "--source-name", "toy",
                    "--device", "cpu", "--precision", "fp32", "--workers", "0", "--size", "64",
                    "--rank", "8", "--batch-size", "2", "--microbatch-size", "1", "--epochs", "2",
                    "--queries", "3", "--val-mode", "whole", "--mode", "whole", "--probe-every", "1",
                    "--dinov3-repo", tmp]
            for name in ("backbone", "head", "bpe"):
                common += ["--"+name, tmp, "--"+name+"-sha256", "1"*64]
            target = ["--manifest", str(tgt), "--dataset-name", "test"]
            def run(tag, cmd, *args):
                train.main([cmd, *common, "--output", str(root/tag), *args])
            def latest(tag):
                return torch.load(root/tag/"latest.pt", weights_only=True)
            extra = root/"extra.json"
            extra.write_text('["lake","river"]')
            vocab = root/"vocab.json"
            vocab.write_text(json.dumps(dict(aux=["lake", "river", "forest", "park", "sand"],
                                            heldout=["rail"], reviewed=True)))
            def enc(*args, **kwargs):
                torch.manual_seed(42)
                return MockTextEncoder()
            with patch.object(legacy, "load_encoder", enc):
                from variants import ARMS
                for arm in ARMS:
                    args = ["--arm", arm]
                    if arm == "K2":
                        args += ["--vocab", str(vocab)]
                    if arm == "K3":
                        wide = root/"wide.json"
                        wide.write_text(json.dumps(dict(aux=json.loads(vocab.read_text())["aux"]+[f"aux {i}" for i in range(123)],
                                                        heldout=["rail"], reviewed=True)))
                        args += ["--vocab", str(wide), "--parent-vocab", str(vocab)]
                    run(arm, "train", *args)
                    self.assertEqual(len(list((root/arm).glob("*.pt"))), 2)
                    run(arm+"ev", "eval", *target, "--checkpoint", str(root/arm/"best.pt"))
                    if arm in ("K2", "E04", "XQ-A"):
                        run("re"+arm, "train", *args, "--max-steps", "1")
                        run("re"+arm, "train", *args, "--resume")
                        a, b = latest(arm), latest("re"+arm)
                        for k, v in a["model"]["head"].items():
                            torch.testing.assert_close(v, b["model"]["head"][k], rtol=0, atol=0)
                import protocol
                def report_for(name):
                    return json.loads((root/(name+"ev")/"report.json").read_text())
                run("E00-CE", "train", "--arm", "E00", "--bce", "0")
                run("E00-CEev", "eval", *target, "--checkpoint", str(root/"E00-CE/best.pt"))
                run("photo", "train", "--arm", "E00", "--treatment", "TS01")
                run("photoev", "eval", *target, "--checkpoint", str(root/"photo/best.pt"))
                contrast = compare([report_for("E00"),report_for("photo")])
                self.assertEqual(contrast["ablation"]["treatment"], "E00/TS01")
                with self.assertRaises(ValueError):
                    compare([report_for("photo"),report_for("E01")])
                with self.assertRaises(ValueError):
                    compare([report_for("photo"),report_for("E00")])
                for x, y in protocol.PAIRS:
                    checked = compare([report_for(x), report_for(y)])
                    self.assertEqual(checked["ablation"]["control"], x)
                for key, value in (("seed", 99), ("kd", 5.), ("mode", "slide"),
                                   ("completed_source_run", False), ("limit", 1)):
                    row = report_for("K2")
                    dst = row if key in row else row["checkpoint_training"]
                    if key == "kd":
                        dst = dst["recipe"]
                    dst[key] = value
                    with self.assertRaises(ValueError):
                        compare([report_for("K1"), row])
                with self.assertRaises(ValueError):
                    compare([report_for("E01"), report_for("E02")])
                run("flat", "eval", *target, "--checkpoint", str(root/"E04/best.pt"),
                    "--intervention", "flat-rgb")
                flat = json.loads((root/"flat/report.json").read_text())
                self.assertIn("sensitivity", compare([report_for("E04"), flat], sensitivity=True))
                with self.assertRaises(ValueError):
                    compare([report_for("E03"), flat], sensitivity=True)
                with self.assertRaises(ValueError):
                    compare([report_for("E03"), flat])
                one = latest("K1")["model"]["head"]
                two = latest("K2")["model"]["head"]
                self.assertTrue(any(not torch.equal(one[k], two[k]) for k in one))
                from preflight import summarize
                self.assertIn("adapter.ratio", summarize(root/"K1")["signals"])
                self.assertIn("global", summarize(root/"E04")["coverage"])
                run("binary", "eval", *target, "--checkpoint", str(root/"E04/best.pt"),
                    "--binary-threshold", "0.5")
                joint = json.loads((root/"E04ev/report.json").read_text())
                binary = json.loads((root/"binary/report.json").read_text())
                self.assertEqual(joint["confusion_matrix"], binary["confusion_matrix"])
                self.assertIn("binary", binary)
                cm = lambda obj: torch.tensor(obj["confusion_matrix"])
                self.assertTrue(torch.equal(cm(joint), cm(binary["gt_band"])+cm(binary["interior"])))
                self.assertIn("binary_rule", compare([binary, binary], overview=True))
                other = copy.deepcopy(binary)
                other["binary"]["threshold"] = .75
                with self.assertRaisesRegex(ValueError, "decision rule"):
                    compare([binary, other])
                run("detail", "eval", *target, "--checkpoint", str(root/"XQ-A/best.pt"),
                    "--binary-threshold", "0.5", "--detail-audit")
                detailed = json.loads((root/"detail/report.json").read_text())
                self.assertEqual(detailed["confusion_matrix"], report_for("XQ-A")["confusion_matrix"])
                totals = detailed["detail_audit"]["total"]
                self.assertEqual(totals["valid"], sum(detailed["gt_pixels"].values()))
                self.assertEqual(totals["before_right"]+totals["net_correct"], cm(detailed).diag().sum().item())
                from preflight import summarize
                pilot = summarize(root/"XQ-A", 0)
                self.assertTrue(pilot["anchor_support"]["local"])
                self.assertIn("detail.local_fused.mean_margin", pilot["signals"])
                run("kregion", "eval", *target, "--checkpoint", str(root/"K1/best.pt"), "--regions")
                kr = json.loads((root/"kregion/report.json").read_text())
                self.assertEqual(kr["confusion_matrix"], report_for("K1")["confusion_matrix"])
                self.assertIn("components", kr)
                self.assertNotIn("binary", kr)
                run("native", "native", *target)
                info = json.loads(tgt.read_text())
                idx = root/"index.json"
                idx.write_text(json.dumps(dict(model="test-only", weights="toy", protocol="identity",
                    classes=json.loads((root/"classes.json").read_text()),
                    masks={r["sample_id"]:r["sem_seg_file_name"] for r in info["val"]})))
                ref = external(tgt, idx, "test")
                self.assertAlmostEqual(ref["miou_percent"], 100.)
                rows = [ref, json.loads((root/"native/report.json").read_text())]
                self.assertTrue(compare(rows)["same_target_images_and_labels"])
                ref["target_data_sha256"] = "tampered"
                with self.assertRaises(ValueError):
                    compare(rows)
                old = root/"historical"
                old.mkdir()
                old_args = common[:common.index("--queries")]+common[common.index("--dinov3-repo"):]
                a = legacy.parse(["train", *old_args, "--output", str(old), "--arm", "N03"])
                legacy.train(a, CPU, legacy.source_identity(src))
                run("diag", "diagnose", *target, "--checkpoint", str(old/"best.pt"),
                    "--extra", str(extra), "--pair", "car", "road", "--largest", "1", "--host-maps")
                report = json.loads((root/"diag/report.json").read_text())
                self.assertTrue(report["stress_only"])
                with self.assertRaises(ValueError):
                    compare([report, report])
                self.assertIn("intervention", report)
                self.assertIn("auc", report["histograms"]["gate"])
                state = torch.load(old/"best.pt", weights_only=True)
                state["meta"]["code"] = {}
                with self.assertRaises(ValueError):
                    verify(state, legacy.source_identity(src), "toy", a.hashes)


class GuardTests(unittest.TestCase):
    def test_source_family_and_lock(self):
        from audit import counts, check
        self.assertTrue(check().startswith("f6d170c"))
        with tempfile.TemporaryDirectory() as td:
            src = manifest(Path(td), "audit", 2, 1)
            data = legacy.ManifestData(src, "train")
            result = counts(data, {"family":["road", "car"]})
            self.assertEqual(result["family"]["car"]["images"], 2)
            with self.assertRaises(ValueError):
                counts(data, {"family":["road", "missing"]})

    def test_interaction(self):
        args = legacy.parse(["train", "--arm", "N00", "--source-name", "source"]+
            sum((["--"+x, "toy"] for x in ("source-manifest", "output", "dinov3-repo", "bpe", "head", "backbone")), [])+
            sum((["--"+x+"-sha256", "1"*64] for x in ("bpe", "head", "backbone")), []))
        rows = []
        for i, arm in enumerate(legacy.ARMS):
            args.arm = arm
            meta = legacy.make_meta(args, {}, 5)
            rows.append(dict(dataset="toy", ordered_ids_sha256="ids", target_data_sha256="hash",
                vocab_sha256="words", images=3, ignore_id=255, eval_classes=["a", "b"],
                checkpoint_training=meta, miou_percent=[60., 62., 63., 64.][i], mode="whole"))
        self.assertEqual(compare(rows)["interaction_pp"], -1.)
        rows[-1]["mode"] = "whole_plus_slide"
        with self.assertRaises(ValueError):
            compare(rows)

    def test_explicit_spatial_targets(self):
        # A pure top-left anchor must be selected by pixel (4,4) of the bottom-right cell.
        weights = torch.zeros(1, 9, 8, 8)
        weights[:, 0] = 1.
        mass = torch.tensor([[[1., 0.], [0., 1.], [0., 1.], [0., 1.]]])
        label = torch.full((1, 8, 8), 255)
        label[0, 4, 4] = 0
        loss, cov = match_loss(weights, mass, label, (2, 2), 255, .75)
        self.assertEqual(cov.item(), 1/64)
        self.assertEqual(loss.item(), 0.)
