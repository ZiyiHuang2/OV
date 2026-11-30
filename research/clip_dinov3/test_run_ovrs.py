from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from run_ovrs import accumulate, limit_recovery_checkpoints, remove_completed_recovery, summarize


class OVRSComparisonTest(unittest.TestCase):
    def test_ignore_and_held_class_metrics(self):
        confusion = np.zeros((3, 3), dtype=np.int64)
        target = np.array([[0, 0, 1], [1, 255, 255]])
        prediction = np.array([[0, 1, 1], [0, 2, 1]])
        accumulate(confusion, target, prediction, ignore=255)
        np.testing.assert_array_equal(confusion, [[1, 1, 0], [1, 1, 0], [0, 0, 0]])
        report = summarize(confusion, ['seen'], ['seen', 'held', 'empty'])
        self.assertAlmostEqual(report['seen_miou'], 100 / 3)
        self.assertAlmostEqual(report['unseen_miou'], 100 / 3)
        self.assertAlmostEqual(report['harmonic_iou'], 100 / 3)
        self.assertIsNone(report['class_iou']['empty'])

    def test_full_vocabulary_scores_and_zero_harmonic(self):
        confusion = np.array([[3, 0], [2, 0]])
        test_classes = ['seen', 'held']
        report = summarize(confusion, test_classes, test_classes)
        self.assertEqual(report['miou_percent'], 30.0)
        self.assertIsNone(report['unseen_miou'])
        report = summarize(confusion, ['seen'], test_classes)
        self.assertEqual(report['harmonic_iou'], 0.0)

    def test_prediction_shape_and_class_ids_are_enforced(self):
        confusion = np.zeros((2, 2), dtype=np.int64)
        with self.assertRaisesRegex(ValueError, 'Prediction shape'):
            accumulate(confusion, np.zeros((2, 2), dtype=int), np.zeros((1, 2), dtype=int), ignore=255)
        with self.assertRaisesRegex(ValueError, 'outside the evaluation vocabulary'):
            accumulate(confusion, np.array([[0]]), np.array([[2]]), ignore=255)

    def test_resume_tracks_previous_snapshot_until_final_is_current(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            previous = output / 'model_0004999.pth'
            unrelated = output / 'model_0000999.pth'
            final = output / 'model_final.pth'
            previous.touch()
            unrelated.touch()
            final.touch()
            current = previous
            hook = SimpleNamespace(checkpointer=SimpleNamespace(get_checkpoint_file=lambda: str(current)),
                                   recent_checkpoints=[])
            limit_recovery_checkpoints(hook, output, resume=True)
            self.assertEqual(hook.max_to_keep, 1)
            self.assertEqual(hook.recent_checkpoints, [str(previous)])
            remove_completed_recovery(hook, final)
            self.assertTrue(previous.is_file())
            current = final
            remove_completed_recovery(hook, final)
            self.assertFalse(previous.exists())
            self.assertTrue(unrelated.is_file())
            self.assertTrue(final.is_file())


if __name__ == '__main__':
    unittest.main()
