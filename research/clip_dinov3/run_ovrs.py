"""Run the published OVRS architecture on the audited C-series iSAID splits."""

import argparse
from hashlib import sha256
import importlib
import json
from math import ceil
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from isaid_protocol import (HELD_CLASSES, audit_isaid, file_sha256, held_identity,
                            prepare_isaid_held, read_json)


UPSTREAM_COMMIT = 'aacbb104d3c6d31c311c58725be1c6a010d5421a'
UPSTREAM_PATCH = Path(__file__).resolve().parent / 'upstream_patches' / 'ovrs_isaid.patch'
CLIP_SHA256 = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def write_json(path, value):
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    Path(stream.name).replace(path)


def prepare_data(source, output, split):
    source_audit = audit_isaid(source, output / 'isaid_data_audit.json')
    manifest = source
    training_data_hash = source_audit['data_sha256']
    if split != 'full':
        held_dir = output / 'held_data'
        manifest = held_dir / 'manifest.json'
        if not held_dir.exists():
            prepare_isaid_held(source, held_dir, split, training_data_hash)
        training_data_hash = held_identity(source, manifest, split, training_data_hash)
    return manifest, source_audit, training_data_hash


def load_records(manifest, split):
    return [
        {'image_id': entry['sample_id'],
         'file_name': str((manifest.parent / entry['file_name']).resolve()),
         'sem_seg_file_name': str((manifest.parent / entry['sem_seg_file_name']).resolve())}
        for entry in read_json(manifest)[split]
    ]


def accumulate(confusion, target, prediction, ignore):
    if target.shape != prediction.shape:
        raise ValueError(f'Prediction shape {prediction.shape} differs from mask {target.shape}')
    k = len(confusion)
    valid = target != ignore
    target, prediction = target[valid], prediction[valid]
    if (target < 0).any() or (target >= k).any() or (prediction < 0).any() or (prediction >= k).any():
        raise ValueError('Pixel ID falls outside the evaluation vocabulary')
    confusion += np.bincount(target * k + prediction, minlength=k * k).reshape(k, k)


def summarize(confusion, train_classes, test_classes):
    tp = confusion.diagonal()
    union = confusion.sum(0) + confusion.sum(1) - tp
    ious = [100 * int(i) / int(u) if u else None for i, u in zip(tp, union)]

    def mean_in(names):
        values = [v for name, v in zip(test_classes, ious) if name in names and v is not None]
        return sum(values) / len(values) if values else None

    seen = mean_in(set(train_classes))
    held = mean_in(set(test_classes) - set(train_classes))
    harmonic = None
    if seen is not None and held is not None:
        harmonic = 2 * seen * held / (seen + held) if seen + held else 0.0
    return {'miou_percent': mean_in(set(test_classes)), 'seen_miou': seen, 'unseen_miou': held,
            'harmonic_iou': harmonic, 'class_iou': dict(zip(test_classes, ious)),
            'confusion_matrix': confusion.tolist()}


def verify_upstream(root):
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != UPSTREAM_COMMIT:
        raise ValueError(f'Expected OVRS upstream {UPSTREAM_COMMIT}, found {head}')
    patch_check = subprocess.run(['git', '-C', str(root), 'apply', '--unidiff-zero', '--reverse', '--check',
                                  str(UPSTREAM_PATCH)],
                                 capture_output=True, text=True)
    if patch_check.returncode:
        raise ValueError(f'Apply {UPSTREAM_PATCH} in the pinned OVRS checkout first.\n{patch_check.stderr}')
    diff = subprocess.check_output(['git', '-C', str(root), 'diff', '--binary', 'HEAD'])
    return {'upstream_commit': head, 'upstream_diff_sha256': sha256(diff).hexdigest()}


def limit_recovery_checkpoints(hook, output, resume):
    hook.max_to_keep = 1
    if resume:
        previous = Path(hook.checkpointer.get_checkpoint_file())
        if (previous.parent == output and re.fullmatch(r'model_[0-9]{7,}\.pth', previous.name)
                and previous.is_file()):
            hook.recent_checkpoints.append(str(previous))


def remove_completed_recovery(hook, final_checkpoint):
    if Path(hook.checkpointer.get_checkpoint_file()) == final_checkpoint and final_checkpoint.is_file():
        for snapshot in hook.recent_checkpoints:
            Path(snapshot).unlink(missing_ok=True)


def run(args):
    source, output, root = args.manifest.resolve(), args.output.resolve(), args.upstream.resolve()
    clip_weights = args.clip_weights.resolve()
    upstream = verify_upstream(root)
    if file_sha256(clip_weights) != CLIP_SHA256:
        raise ValueError('Expected the OpenAI CLIP ViT-B/16 weights used by C-series')

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The pinned OVRS implementation requires a visible CUDA GPU')
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.engine.hooks import PeriodicCheckpointer
    from detectron2.evaluation import DatasetEvaluator

    output.mkdir(parents=True, exist_ok=True)
    manifest, audit, training_data_hash = prepare_data(source, output, args.split)
    metadata = read_json(manifest)
    train_path, test_path = (manifest.parent / metadata[key] for key in ('train_classes', 'test_classes'))
    train_classes, test_classes = read_json(train_path), read_json(test_path)
    val_rows = load_records(manifest, 'val')
    ignore = metadata['ignore_label']
    updates = args.updates or ceil(len(metadata['train']) * args.epochs / args.batch_size)

    protocol = {**upstream, 'variant': 'OVRS', 'split': args.split, 'clip_mode': args.clip_mode,
                'clip_weights_sha256': CLIP_SHA256, 'source_manifest_sha256': audit['source_manifest_sha256'],
                'source_data_sha256': audit['data_sha256'], 'training_data_sha256': training_data_hash,
                'manifest': file_sha256(manifest), 'ignore_id': ignore, 'train_classes': train_classes,
                'test_classes': test_classes, 'seed': args.seed, 'batch_size': args.batch_size,
                'steps': updates, 'scheduled_image_draws': updates * args.batch_size, 'size': 384,
                'rotation_angles': [0, 90, 180, 270], 'training_loss': 'foreground-only BCE'}
    protocol_path = output / 'training_protocol.json'
    completion_path = output / 'training_complete.json'
    checkpoint = output / 'model_final.pth'
    if args.mode == 'eval' or args.resume:
        if not protocol_path.is_file() or read_json(protocol_path) != protocol:
            raise ValueError('Training protocol differs from this invocation. Use the original split and options.')
    elif protocol_path.exists() or (output / 'last_checkpoint').exists() or checkpoint.exists():
        raise ValueError('Output contains an existing training run. Use a new directory or --resume.')
    if args.resume and (completion_path.exists() or not (output / 'last_checkpoint').is_file()):
        raise ValueError('Resume requires an unfinished run with a Detectron2 recovery checkpoint.')
    if args.mode == 'eval':
        if not completion_path.is_file() or not checkpoint.is_file():
            raise ValueError('Evaluation requires a completed matched training run in --output.')
        checkpoint_hash = file_sha256(checkpoint)
        completed = read_json(completion_path)
        if completed['checkpoint_sha256'] != checkpoint_hash:
            raise ValueError('Completed checkpoint hash differs from the training record.')

    sys.path.insert(0, str(root))
    os.chdir(root)
    trainer_module = importlib.import_module('train_net')
    clip_module = importlib.import_module('cat_seg.third_party.clip')
    clip_module._MODELS['ViT-B/16'] = str(clip_weights)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    eval_only = args.mode == 'eval'
    train_name, val_name = 'ov_cseries_isaid_train', 'ov_cseries_isaid_val'
    DatasetCatalog.register(train_name, lambda: load_records(manifest, 'train'))
    DatasetCatalog.register(val_name, lambda: val_rows)
    MetadataCatalog.get(train_name).set(stuff_classes=train_classes, ignore_label=ignore)
    MetadataCatalog.get(val_name).set(stuff_classes=test_classes, ignore_label=ignore)
    overrides = [
        'OUTPUT_DIR', str(output), 'SEED', str(args.seed), 'MODEL.WEIGHTS', '',
        'DATASETS.TRAIN', repr((train_name,)), 'DATASETS.TEST', repr((val_name,) if eval_only else ()),
        'MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON', str(train_path),
        'MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON', str(test_path if eval_only else train_path),
        'MODEL.SEM_SEG_HEAD.NUM_CLASSES', str(len(train_classes)),
        'MODEL.SEM_SEG_HEAD.IGNORE_VALUE', str(ignore),
        'MODEL.SEM_SEG_HEAD.CLIP_FINETUNE', args.clip_mode,
        'SOLVER.IMS_PER_BATCH', str(args.batch_size), 'SOLVER.MAX_ITER', str(updates),
        'TEST.EVAL_PERIOD', '0', 'TEST.SLIDING_WINDOW', 'False',
        'INPUT.MIN_SIZE_TEST', '0', 'CUDNN_BENCHMARK', 'False',
    ]
    cfg = trainer_module.setup(SimpleNamespace(config_file=str(root / 'configs/vitb_384.yaml'),
                                                opts=overrides, eval_only=eval_only))
    if not eval_only:
        class RollingTrainer(trainer_module.Trainer):
            def build_hooks(self):
                hooks = super().build_hooks()
                self.recovery_hook = next(hook for hook in hooks if isinstance(hook, PeriodicCheckpointer))
                limit_recovery_checkpoints(self.recovery_hook, output, args.resume)
                return hooks

        trainer = RollingTrainer(cfg)
        clip_model = trainer.model.sem_seg_head.predictor.clip_model
        clip_trainable = sum(p.numel() for p in clip_model.parameters() if p.requires_grad)
        if (clip_trainable == 0) != (args.clip_mode == 'frozen'):
            raise RuntimeError('OVRS CLIP parameters do not match the requested freeze mode.')
        write_json(protocol_path, protocol)
        trainer.resume_or_load(resume=args.resume)
        trainer.train()
        write_json(completion_path, {'checkpoint_sha256': file_sha256(checkpoint),
                   'clip_trainable_parameters': clip_trainable,
                   'trainable_parameters': sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)})
        remove_completed_recovery(trainer.recovery_hook, checkpoint)
        return

    class ComparisonEvaluator(DatasetEvaluator):
        def reset(self):
            self.confusion = np.zeros((len(test_classes), len(test_classes)), dtype=np.int64)
            self.rows = iter(val_rows)
            self.digest = sha256()
            self.images = 0

        def process(self, inputs, outputs):
            for entry, result in zip(inputs, outputs, strict=True):
                row = next(self.rows, None)
                if row is None or entry['image_id'] != row['image_id'] or entry['file_name'] != row['file_name']:
                    raise ValueError('Evaluation samples differ from the declared iSAID order.')
                scores = result['sem_seg']
                if scores.ndim != 3 or scores.shape[0] != len(test_classes) or not torch.isfinite(scores).all():
                    raise ValueError(f'Invalid full-vocabulary prediction for {row["image_id"]}')
                prediction = scores.argmax(dim=0).cpu().numpy()
                with Image.open(row['sem_seg_file_name']) as mask:
                    target = np.asarray(mask, dtype=np.int64)
                accumulate(self.confusion, target, prediction, ignore)
                self.digest.update((row['image_id'] + '\n').encode())
                self.images += 1

        def evaluate(self):
            if self.images != len(val_rows):
                raise ValueError('Evaluation did not cover the full iSAID validation list.')
            metrics = summarize(self.confusion, train_classes, test_classes)
            write_json(output / 'report.json', {**protocol, **completed, **metrics, 'images': self.images,
                       'sample_ids_sha256': self.digest.hexdigest(),
                       'inference': 'whole_tile_four_rotations'})
            return {'sem_seg': {key: value for key, value in metrics.items() if isinstance(value, float)}}

    model = trainer_module.Trainer.build_model(cfg)
    DetectionCheckpointer(model).load(str(checkpoint))
    trainer_module.Trainer.test(cfg, model, evaluators=[ComparisonEvaluator()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('train', 'eval'))
    for flag in ('manifest', 'output', 'upstream', 'clip-weights'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--split', choices=('full', *HELD_CLASSES), default='full')
    parser.add_argument('--clip-mode', choices=('frozen', 'attention'), default='frozen')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=15, help='Approximate sample budget when using OVRS training sampler')
    parser.add_argument('--updates', type=int, help='Override epoch-based sample budget')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or (args.updates is not None and args.updates < 1):
        parser.error('Batch size, epochs and explicit updates must be positive.')
    if args.mode == 'eval' and args.resume:
        parser.error('--resume is only valid for train.')
    run(args)


if __name__ == '__main__':
    main()
