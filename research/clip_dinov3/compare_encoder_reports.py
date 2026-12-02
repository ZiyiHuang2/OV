"""Fail-closed pairing of fixed-epoch C1/D03/D06/G03 source validation reports."""
import argparse
import json
import math
from pathlib import Path

from isaid_protocol import HELD_CLASSES
from prepare_isaid import CLASSES, SPLIT_SIZES, SPLIT_IDS_SHA256
from encoder_identity import CLIP_SHA256, DINO_SHA256


POLICY = dict(epochs=15, planned_steps=11310, schedule='cosine',
              warmup_steps=300, min_lr_ratio=.1, grad_clip=1.)
PROMPT = 'a photo of a {}.'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_report(report, split, variant):
    held = HELD_CLASSES.get(split, ())
    training = report['checkpoint_training']
    expected_train = [name for name in CLASSES if name not in held]
    for key, expected in {
        'test_classes': CLASSES, 'train_classes': expected_train,
        'images': SPLIT_SIZES['val'], 'sample_ids_sha256': SPLIT_IDS_SHA256['val'],
        'checkpoint_epoch': 15, 'checkpoint_steps': 11310,
        'checkpoint_kind': 'evaluation_only', 'inference_sizes': [384],
        'inference_rotations': [0], 'inference_prompts': [PROMPT],
        'native_clip_weight': 0., 'eval_samples': None, 'limit': None,
        'split': 'val', 'dtype': 'float32', 'tf32': False, 'ignore_id': 255,
    }.items():
        require(key in report and report[key] == expected, f'{variant}: invalid {key}')
    for key, expected in {
        'size': 384, 'seed': 42, 'batch_size': 24, 'lr': .001,
        'weight_decay': .01, 'limit': None, 'training_policy': POLICY,
        'prompt': PROMPT, 'dtype': 'float32', 'tf32': False, 'ignore_id': 255,
        'train_classes': expected_train,
    }.items():
        require(key in training and training[key] == expected, f'{variant}: invalid training {key}')
    # A checkpoint predating the shared-decoder switch was necessarily guided.
    # Only migrate that known historical default; do not infer other settings.
    train_config = dict(training['config'])
    if variant == 'C1':
        train_config.setdefault('decoder', 'guided')
    require(report['config'] == train_config, f'{variant}: evaluation config differs')
    require(train_config['variant'] == variant, f'{variant}: wrong checkpoint variant')
    require(train_config['decoder'] == 'guided', f'{variant}: wrong decoder')
    require(not train_config.get('rs') and not train_config.get('pixel'),
            f'{variant}: unexpected supervision switches')
    require(not report.get('stage_audit', False), f'{variant}: use a primary report, not a stage-audit run')
    if variant == 'G03':
        require(report.get('exchange_steps') == 2 and report.get('exchange_mode', 'adaptive') == 'adaptive',
                'G03: primary pair requires two adaptive passes')
    require(report['weights'] == training['weights'] == {'clip': CLIP_SHA256, 'dinov3': DINO_SHA256},
            f'{variant}: unpinned or mismatched checkpoint weights')
    require(training['manifest'] == report['manifest'] == report['checkpoint_train_manifest'],
            f'{variant}: mismatched source manifest')
    require(training['data_sha256'] == report['data_sha256'], f'{variant}: mismatched source identity')
    for digest in (report['checkpoint_sha256'], report['manifest'], report['data_sha256']):
        require(isinstance(digest, str) and len(digest) == 64
                and all(c in '0123456789abcdef' for c in digest), f'{variant}: missing content hash')
    values = report['class_iou']
    require(set(values) == set(CLASSES) and all(isinstance(v, (int, float)) and
            math.isfinite(v) and 0 <= v <= 100 for v in values.values()), f'{variant}: invalid class IoU')
    k = len(CLASSES)
    matrix = report.get('confusion_matrix')
    require(isinstance(matrix, list) and len(matrix) == k and
            all(isinstance(row, list) and len(row) == k and
                all(type(v) is int and v >= 0 for v in row) for row in matrix),
            f'{variant}: invalid confusion matrix')
    gt_counts = [sum(row) for row in matrix]
    require(all(n > 0 for n in gt_counts) and sum(gt_counts) <= SPLIT_SIZES['val']*256*256,
            f'{variant}: invalid GT pixel support')
    for i, c in enumerate(CLASSES):
        union = gt_counts[i] + sum(row[i] for row in matrix) - matrix[i][i]
        reconstructed = 100*matrix[i][i]/union
        require(math.isclose(values[c], reconstructed, abs_tol=1e-5),
                f'{variant}: IoU disagrees with confusion matrix for {c}')
    seen = sum(values[c] for c in expected_train)/len(expected_train)
    unseen = sum(values[c] for c in held)/len(held) if held else None
    harmonic = 2*seen*unseen/(seen+unseen) if held and seen+unseen else (0. if held else None)
    for key, expected in (('miou_percent', sum(values.values())/len(CLASSES)),
                          ('seen_miou', seen), ('unseen_miou', unseen), ('harmonic_iou', harmonic)):
        actual = report[key]
        require(actual is None if expected is None else isinstance(actual, (int, float))
                and math.isclose(actual, expected, abs_tol=1e-5), f'{variant}: inconsistent {key}')


def compare(split, baseline, candidate, candidate_variant='D03'):
    require(split in ('Full15', *HELD_CLASSES), 'Unknown source split')
    require(candidate_variant in ('D03', 'D06', 'G03'), 'Invalid primary comparison variant')
    validate_report(baseline, split, 'C1')
    validate_report(candidate, split, candidate_variant)
    for key in ('manifest', 'data_sha256', 'weights', 'sample_ids_sha256', 'train_classes'):
        require(baseline[key] == candidate[key], f'Pair mismatch: {key}')
    require([sum(row) for row in baseline['confusion_matrix']] ==
            [sum(row) for row in candidate['confusion_matrix']], 'Pair mismatch: GT pixel support')
    require({k: v for k, v in baseline['config'].items() if k != 'variant'} ==
            {k: v for k, v in candidate['config'].items() if k != 'variant'}, 'Pair config mismatch')
    keys = ('miou_percent', 'seen_miou', 'unseen_miou', 'harmonic_iou')
    return {'split': split, 'baseline': 'C1', 'candidate': candidate_variant,
            'checkpoint_sha256': {'C1': baseline['checkpoint_sha256'],
                                  candidate_variant: candidate['checkpoint_sha256']},
            'metrics': {key: { 'C1': baseline[key], candidate_variant: candidate[key],
                      'delta_pp': None if baseline[key] is None else candidate[key]-baseline[key]}
                        for key in keys},
            'class_delta_pp': {c: candidate['class_iou'][c]-baseline['class_iou'][c] for c in CLASSES},
            'resources': {name: {k: r.get(k) for k in ('trainable_parameters', 'resident_parameters', 'ms_per_image', 'peak_cuda_mib')}
                          for name, r in (('C1', baseline), (candidate_variant, candidate))},
            'note': 'Fixed-epoch deltas only; no selection or matched-Seen claim. Resource comparisons require the same GPU and measurement conditions.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=('Full15', *HELD_CLASSES), required=True)
    p.add_argument('--c1', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--variant', choices=('D03', 'D06', 'G03'), default='D03')
    args = p.parse_args()
    reports = [json.loads(path.read_text(encoding='utf-8')) for path in (args.c1, args.candidate)]
    print(json.dumps(compare(args.split, *reports, args.variant), indent=2, allow_nan=False, ensure_ascii=False))


if __name__ == '__main__':
    main()
