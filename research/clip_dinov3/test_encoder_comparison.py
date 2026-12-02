"""CPU evidence for the matched encoder comparison; no pretrained-data claims."""
from copy import deepcopy
from dataclasses import asdict
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from combination_core import CombinationCore, Config, DINO_MATCHED_VARIANTS, segmentation_loss
from compare_encoder_reports import compare, POLICY, PROMPT
from isaid_protocol import HELD_CLASSES
from prepare_isaid import CLASSES, SPLIT_IDS_SHA256
from encoder_identity import CLIP_SHA256, DINO_SHA256


class TestMatchedHeads(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.grid = (3, 4)
        self.c = torch.randn(2, 12, 8)
        self.d = torch.randn(2, 12, 12)
        self.text = torch.randn(12, 8)
        self.ds = tuple(torch.randn(2, 12, 12) for _ in range(4))
        self.cs = tuple(torch.randn(2, 12, 12) for _ in range(12))
        self.guides = ((None, self.ds[2]), (None, self.ds[0]))

    def model(self, variant):
        return CombinationCore(Config(variant), 12, 8, 12, 12)

    def run_head(self, model, text=None, **kwargs):
        dual = model.cfg.uses_clip_visual
        guides = ((self.cs[7], self.ds[2]), (self.cs[3], self.ds[0])) if dual else self.guides
        return model(self.c if dual else None, self.d, self.text if text is None else text,
                     20., self.grid, (15, 19), self.cs if dual else (),
                     self.ds * 3 if model.cfg.dino_capacity_control else self.ds, guides, **kwargs)

    def test_factorial_zero_initialization_and_reference(self):
        base = self.run_head(self.model('D01').eval())['logits']
        for variant in DINO_MATCHED_VARIANTS:
            with self.subTest(variant=variant):
                model = self.model(variant).eval()
                r = self.run_head(model, score_stage='both')
                torch.testing.assert_close(r['logits'], base, rtol=0, atol=0)
                self.assertFalse(hasattr(model, 'clip_merge'))
                self.assertNotIn('native_scores', r)
                self.assertEqual('decoder' in model._modules, variant != 'D04')
                self.assertEqual('merge' in model._modules, variant != 'D05')
                torch.testing.assert_close(r['reference_scores']*20, r['coarse_logits'])
                if model.cfg.has_decoder:
                    with patch.object(model.decoder, 'forward', side_effect=AssertionError('decoder used')):
                        coarse = self.run_head(model, score_stage='coarse')
                    torch.testing.assert_close(coarse['coarse_logits'], r['coarse_logits'])

    def test_dino_capacity_control(self):
        # Full production widths: D06 is within 5% of C1 head capacity.
        count = lambda v: sum(p.numel() for p in CombinationCore(Config(v),12).parameters())
        c1, d03, d06 = (count(v) for v in ('C1','D03','D06'))
        self.assertLess(abs(d06/c1-1), .05)
        self.assertGreater(d06, d03)
        model = self.model('D06')
        self.assertFalse(hasattr(model,'clip_merge'))
        self.assertEqual(len(model.dino_merge.proj),12)
        self.assertEqual(model.dino_merge.proj[0][-1].out_features,192)
        with self.assertRaisesRegex(ValueError,'Layer count'):
            model(self.c if model.cfg.uses_clip_visual else None, self.d, self.text,
                  20., self.grid,(15,19),dino_layers=self.ds,guides=self.guides)

    def test_dino_factorial_isolation(self):
        full, layers, decoder = (self.model(v).eval() for v in ('D03', 'D04', 'D05'))
        with torch.no_grad():
            full.merge[-1].weight.normal_(std=.01)
            for name in ('base', 'merge', 'dino_merge'):
                getattr(layers, name).load_state_dict(getattr(full, name).state_dict())
            torch.testing.assert_close(self.run_head(full)['logits'], self.run_head(layers)['logits'])
            full.merge[-1].weight.zero_()
            full.decoder.out.weight.normal_(std=.01)
            for name in ('base', 'decoder'):
                getattr(decoder, name).load_state_dict(getattr(full, name).state_dict())
            torch.testing.assert_close(self.run_head(full)['logits'], self.run_head(decoder)['logits'])

    def test_trainable_gradients_and_vocab_and_ignore(self):
        model = self.model('D03')
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        y = torch.randint(0, 12, (2, 15, 19))
        y[:, :3] = 255
        for _ in range(3):
            opt.zero_grad()
            logits = self.run_head(model)['logits']
            logits.retain_grad()
            segmentation_loss(logits, y).backward()
            self.assertTrue((logits.grad[:, :, :3] == 0).all())
            opt.step()
        for name, param in model.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        for name in ('base', 'dino_merge', 'merge', 'decoder'):
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in getattr(model, name).parameters()), name)
        model.eval()
        for k in (1, 12, 15, 23):
            text = torch.randn(k, 8)
            output = self.run_head(model, text)['logits']
            perm = torch.randperm(k)
            torch.testing.assert_close(self.run_head(model, text[perm])['logits'], output[:, perm],
                                       atol=2e-5, rtol=2e-5)
        with self.assertRaisesRegex(ValueError, 'Ground truth'):
            self.run_head(model, labels=y)
        with self.assertRaisesRegex(ValueError, 'CLIP image'):
            model(self.c, self.d, self.text, 20., self.grid, (15,19), dino_layers=self.ds, guides=self.guides)

    def test_exchange_identity_shared_initialization_and_control(self):
        torch.manual_seed(8)
        c1 = self.model('C1').eval()
        torch.manual_seed(8)
        g3 = self.model('G03').eval()
        for name, param in c1.state_dict().items():
            torch.testing.assert_close(g3.state_dict()[name], param, rtol=0, atol=0)
        baseline = self.run_head(c1)['logits']
        torch.testing.assert_close(self.run_head(g3)['logits'], baseline, rtol=0, atol=0)
        with torch.no_grad():
            g3.exchange.gain.fill_(1)
        torch.testing.assert_close(self.run_head(g3, exchange_steps=0)['logits'], baseline, rtol=0, atol=0)
        one = self.run_head(g3, exchange_steps=1)['logits']
        two = self.run_head(g3, exchange_steps=2)['logits']
        self.assertFalse(torch.allclose(one, two))
        perm = torch.randperm(12)
        torch.testing.assert_close(self.run_head(g3, self.text[perm], exchange_steps=2)['logits'],
                                   two[:, perm], atol=3e-5, rtol=3e-5)
        self.assertEqual(self.run_head(g3, torch.randn(15,8))['logits'].shape, (2,15,15,19))
        with self.assertRaises(ValueError):
            self.run_head(c1, exchange_steps=1)
        g3.train()
        with self.assertRaises(ValueError):
            self.run_head(g3, exchange_steps=0)

    def test_exchange_counterfactuals_hold_strength_fixed(self):
        exchange = self.model('G03').exchange.eval()
        exchange.gain.data.fill_(.9)
        seed = torch.randn(2,12,12)
        reference = torch.randn_like(seed)
        one, a1 = exchange(seed,reference,self.d,self.text,self.grid,steps=1,diagnostics=True)
        adaptive, alpha = exchange(seed,reference,self.d,self.text,self.grid,steps=2,diagnostics=True)
        static, alpha_static = exchange(seed,reference,self.d,self.text,self.grid,steps=2,
                                      mode='matched_static',diagnostics=True)
        direct, alpha_direct = exchange(seed,reference,self.d,self.text,self.grid,steps=2,
                                        mode='matched_self',diagnostics=True)
        geometry, alpha_geometry = exchange(seed,reference,self.d,self.text,self.grid,steps=2,
                                            mode='matched_geometry',diagnostics=True)
        first_target = seed+(one-seed)/a1[...,None]
        torch.testing.assert_close(static, seed+alpha[...,None]*(first_target-seed),atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(direct, seed+alpha[...,None]*(reference-seed),atol=2e-6,rtol=2e-6)
        for alternative in (alpha_static,alpha_direct,alpha_geometry):
            torch.testing.assert_close(alternative,alpha,atol=0,rtol=0)
        self.assertFalse(torch.allclose(adaptive,static))
        self.assertFalse(torch.allclose(geometry,direct))
        torch.testing.assert_close(exchange(seed,reference,self.d,self.text,self.grid,steps=1,
                                            mode='matched_static'),one,atol=0,rtol=0)
        # Negative coefficients are a possible learned outcome: verify same
        # algebra and explicitly do not imply protection of CLIP semantics.
        exchange.gain.data.fill_(-.9)
        _, alpha_negative = exchange(seed,reference,self.d,self.text,self.grid,diagnostics=True)
        direct, other = exchange(seed,reference,self.d,self.text,self.grid,mode='matched_self',diagnostics=True)
        self.assertTrue((alpha_negative < 0).all())
        torch.testing.assert_close(alpha_negative,other,atol=0,rtol=0)
        torch.testing.assert_close(direct,seed+other[...,None]*(reference-seed),atol=2e-6,rtol=2e-6)
        with self.assertRaises(ValueError):
            exchange(seed,reference,self.d,self.text,self.grid,steps=0,mode='matched_self')
        exchange.train()
        with self.assertRaises(ValueError):
            exchange(seed,reference,self.d,self.text,self.grid,mode='matched_static')

    def test_exchange_stage_audit_and_vocab_permutation(self):
        model = self.model('G03').eval()
        model.exchange.gain.data.fill_(1)
        for mode in ('adaptive','matched_static','matched_self','matched_geometry'):
            r = self.run_head(model,score_stage='both',exchange_mode=mode)
            self.assertEqual(r['exchange_strength'].shape,(2,3,4))
            self.assertEqual(r['pre_exchange_logits'].shape,r['coarse_logits'].shape)
            perm = torch.randperm(12)
            reordered = self.run_head(model,self.text[perm],exchange_mode=mode)['logits']
            torch.testing.assert_close(reordered,r['logits'][:,perm],atol=3e-5,rtol=3e-5)

    def test_exchange_bound_and_no_encoder_gradients(self):
        exchange = self.model('G03').exchange
        exchange.gain.data.fill_(1)
        seed = torch.randn(2,12,12,requires_grad=True)
        ref = torch.randn(2,12,12,requires_grad=True)
        dino = self.d.clone().requires_grad_()
        out = exchange(seed, ref, dino, self.text, self.grid, steps=1)
        lo = ref.detach().amin(1, keepdim=True)
        hi = ref.detach().amax(1, keepdim=True)
        bound = .25*torch.maximum((seed-lo).abs(), (seed-hi).abs())
        self.assertTrue(((out-seed).abs() <= bound+1e-6).all())
        out.square().mean().backward()
        self.assertIsNone(ref.grad)
        self.assertIsNone(dino.grad)
        for name, p in exchange.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all(), name)


def fixture_report(split, variant):
    held = HELD_CLASSES.get(split, ())
    train = [c for c in CLASSES if c not in held]
    config = asdict(Config(variant))
    r = dict(test_classes=CLASSES, train_classes=train, images=6363,
             sample_ids_sha256=SPLIT_IDS_SHA256['val'], checkpoint_epoch=15,
             checkpoint_steps=11310, checkpoint_kind='evaluation_only',
             inference_sizes=[384], inference_rotations=[0], inference_prompts=[PROMPT],
             native_clip_weight=0., eval_samples=None, limit=None, split='val',
             dtype='float32', tf32=False, ignore_id=255, config=config,
             weights={'clip':CLIP_SHA256,'dinov3':DINO_SHA256}, manifest='a'*64,
             checkpoint_train_manifest='a'*64, data_sha256='b'*64,
             checkpoint_sha256='c'*64, class_iou={c: 50. for c in CLASSES},
             confusion_matrix=[[2 if j == i else 1 if j == (i+1)%15 else 0
                                for j in range(15)] for i in range(15)],
             miou_percent=50., seen_miou=50., unseen_miou=50. if held else None,
             harmonic_iou=50. if held else None)
    r['checkpoint_training'] = dict(size=384, seed=42, batch_size=24, lr=.001,
        weight_decay=.01, limit=None, training_policy=POLICY.copy(), config=config,
        prompt=PROMPT, dtype='float32', tf32=False, ignore_id=255, train_classes=train,
        weights=r['weights'], manifest=r['manifest'], data_sha256=r['data_sha256'])
    if variant == 'G03':
        r['exchange_steps'] = 2
        r['exchange_mode'] = 'adaptive'
    return deepcopy(r)


class TestReportComparison(unittest.TestCase):
    def test_matched_reports(self):
        for split in ('Full15','H1','H2'):
            for variant in ('D03','D06','G03'):
                r = compare(split, fixture_report(split,'C1'), fixture_report(split,variant),variant)
                self.assertEqual(r['metrics']['miou_percent']['delta_pp'],0.)
                self.assertEqual(len(r['class_delta_pp']),15)

    def test_reject_invalid_evidence(self):
        baseline = fixture_report('H1','C1')
        for mutation in ('matrix','weights','gt','training_prompt','training_vocab'):
            bad = fixture_report('H1','D03')
            if mutation == 'matrix':
                bad['confusion_matrix'][0][0] += 1
            elif mutation == 'weights':
                bad['weights']['clip'] = 'a'*64
                bad['checkpoint_training']['weights']['clip'] = 'a'*64
            elif mutation == 'gt':
                # Same IoU but different valid GT pixel support.
                bad['confusion_matrix'] = [[2*v for v in row] for row in bad['confusion_matrix']]
            elif mutation == 'training_prompt':
                bad['checkpoint_training']['prompt'] = 'other {}'
            elif mutation == 'training_vocab':
                bad['checkpoint_training']['train_classes'] = CLASSES
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare('H1',baseline,bad)
        bad = fixture_report('H1','G03')
        bad['exchange_mode'] = 'matched_static'
        with self.assertRaises(ValueError):
            compare('H1',baseline,bad,'G03')

    def test_legacy_guided_default(self):
        baseline = fixture_report('H1','C1')
        # Runner normalizes historical decoder default in eval config.
        baseline['checkpoint_training']['config'] = dict(baseline['checkpoint_training']['config'])
        del baseline['checkpoint_training']['config']['decoder']
        compare('H1',baseline,fixture_report('H1','D03'))

    def test_reject_wrong_protocol(self):
        baseline = fixture_report('H1','C1')
        for key, value in (('images',512),('inference_rotations',[0,90,180,270]),
                           ('checkpoint_steps',11309),('sample_ids_sha256','other'),
                           ('train_classes',CLASSES),('native_clip_weight',.75),
                           ('seen_miou',99.),('data_sha256','other')):
            bad = fixture_report('H1','D03')
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare('H1',baseline,bad)
        bad = fixture_report('H1','D03')
        bad['checkpoint_training']['training_policy']['warmup_steps']=0
        with self.assertRaises(ValueError):
            compare('H1',baseline,bad)


@unittest.skipUnless(importlib.util.find_spec('clip') and importlib.util.find_spec('dinov3'),
                     'Pinned upstream source dependencies are not installed')
class TestPinnedEncoderIntegration(unittest.TestCase):
    def test_real_untrained_encoder_apis_and_text_parity(self):
        # Exercise upstream model architectures with random weights, not
        # synthetic substitute implementations or claimed pretrained results.
        from clip.model import CLIP
        from dinov3.hub.backbones import dinov3_vitb16, Weights
        from combination_model import CSeriesSegmenter
        source = CLIP(512, 32, 2, 64, 16, 8, 128, 64, 1, 1).eval()
        tokens = torch.tensor([[1, 3, 127, 0, 0, 0, 0, 0],
                               [1, 8, 12, 127, 0, 0, 0, 0]])
        expected = source.encode_text(tokens).detach()
        dino = dinov3_vitb16(pretrained=False, weights=Weights.LVD1689M).eval()
        with patch('model.verify_weights', return_value='random-fixture'), \
             patch('model.clip.load', return_value=(source, None)), \
             patch('model.dinov3_vitb16', return_value=dino), \
             patch('model.torch.load', return_value=dino.state_dict()):
            model = CSeriesSegmenter(Path('clip'),Path('dino'),64,Config('D03'),CLASSES[:12])
        self.assertFalse(hasattr(model.clip,'visual'))
        torch.testing.assert_close(model.clip.encode_text(tokens), expected, rtol=0, atol=0)
        images = torch.randint(0,256,(1,3,64,64),dtype=torch.uint8)
        model.train()
        self.assertFalse(model.clip.training)
        self.assertFalse(model.dino.training)
        with patch.object(dino,'get_intermediate_layers',wraps=dino.get_intermediate_layers) as extract:
            output = model(images, torch.randn(12,512))['logits']
            self.assertEqual(extract.call_count,1)
        segmentation_loss(output,torch.randint(0,12,(1,64,64))).backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.clip.parameters()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.dino.parameters()))
        self.assertTrue(model.audit_features(images)['encoder_equivalence_checked'])
        model.eval()
        self.assertEqual(model(images,torch.randn(15,512))['logits'].shape,(1,15,64,64))
        # D06 must read twelve *real* layers, and use the same guides as D03.
        _, d3, _, ds3, guides3, _ = model.extract(images)
        model.config = Config('D06')
        model.core = CombinationCore(model.config,12).eval()
        with patch.object(dino,'get_intermediate_layers',wraps=dino.get_intermediate_layers) as extract:
            _, d6, _, ds6, guides6, _ = model.extract(images)
            self.assertEqual(extract.call_count,1)
        self.assertEqual(len(ds6),12)
        torch.testing.assert_close(d6,d3)
        for a,b in zip(guides3,guides6):
            torch.testing.assert_close(a[1],b[1])
        self.assertEqual(model(images,torch.randn(15,512))['logits'].shape,(1,15,64,64))


if __name__ == '__main__':
    unittest.main()
