"""Ignore-aware scoring and connected-component diagnostics for B0 follow-up."""
from collections import Counter

import numpy as np
from scipy import ndimage


CONNECTIVITY = np.ones((3, 3), dtype=bool)


class Confusion:
    def __init__(self, classes, seen, *, allow_abstentions=False):
        self.classes = tuple(classes)
        self.seen = None if seen is None else set(seen)
        self.matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
        self.abstained = np.zeros(len(classes), dtype=np.int64) if allow_abstentions else None

    def add(self, truth, prediction):
        k = len(self.classes)
        if self.abstained is not None:
            keep = prediction != -1
            self.abstained += np.bincount(truth[~keep], minlength=k)
            truth, prediction = truth[keep], prediction[keep]
        self.matrix += np.bincount(truth * k + prediction, minlength=k * k).reshape(k, k)

    def report(self):
        correct = self.matrix.diagonal()
        union = self.matrix.sum(0) + self.matrix.sum(1) - correct
        if self.abstained is not None:
            union += self.abstained
        iou = {name: float(100 * correct[i] / union[i]) if union[i] else None
               for i, name in enumerate(self.classes)}

        def mean(names):
            values = [iou[name] for name in names if iou[name] is not None]
            return sum(values) / len(values) if values else None

        seen = held = None
        if self.seen is not None:
            seen = mean(name for name in self.classes if name in self.seen)
            held = mean(name for name in self.classes if name not in self.seen)
        harmonic = None
        if seen is not None and held is not None:
            harmonic = 2 * seen * held / (seen + held) if seen + held else 0.
        report = {"miou_percent": mean(self.classes), "seen_miou_percent": seen,
                  "held_miou_percent": held, "hiou_percent": harmonic,
                  "class_iou_percent": iou, "confusion": self.matrix.tolist()}
        if self.abstained is not None:
            report["abstained_by_truth"] = dict(zip(self.classes, self.abstained.tolist()))
        return report


class LabeledImage:
    def __init__(self, target, ignore, baseline):
        self.target = target
        self.valid = target != ignore
        self.truth = target[self.valid]
        self.baseline = baseline
        self.object_ids = np.zeros(target.shape, dtype=np.int32)
        categories = []
        for category in np.unique(self.truth):
            components, count = ndimage.label(target == category, structure=CONNECTIVITY)
            self.object_ids[components > 0] = components[components > 0] + len(categories)
            categories.extend([int(category)] * count)
        self.categories = np.asarray(categories, dtype=np.int64)
        self.sizes = self.count_pixels(self.valid)
        self.baseline_found = self.found(baseline == target)
        border = np.zeros(target.shape, dtype=bool)
        border[[0, -1], :] = True
        border[:, [0, -1]] = True
        self.at_edge = self.count_pixels(border) > 0

    def count_pixels(self, mask):
        return np.bincount(self.object_ids[mask], minlength=len(self.categories) + 1)[1:]

    def found(self, mask):
        return 2 * self.count_pixels(mask) >= self.sizes

    def coverage(self, spatial, correct_candidate, classes, counts):
        spatial_objects = self.count_pixels(spatial & self.valid)
        candidate_objects = self.count_pixels(correct_candidate & self.valid)
        valid_classes = self.truth
        spatial_classes = self.target[spatial & self.valid]
        candidate_classes = self.target[correct_candidate & self.valid]
        pixel_counts = [np.bincount(c, minlength=len(classes))
                        for c in (valid_classes, spatial_classes, candidate_classes)]
        for i, name in enumerate(classes):
            selected = self.categories == i
            counts[name].update(
                valid_pixels=int(pixel_counts[0][i]), covered_pixels=int(pixel_counts[1][i]),
                candidate_pixels=int(pixel_counts[2][i]), objects=int(selected.sum()),
                objects_covered_any=int((selected & (spatial_objects > 0)).sum()),
                objects_covered_half=int((selected & (2 * spatial_objects >= self.sizes)).sum()),
                objects_with_candidate_any=int((selected & (candidate_objects > 0)).sum()),
                objects_with_candidate_half=int((selected & (2 * candidate_objects >= self.sizes)).sum()),
            )

    def baseline_error_coverage(self, spatial, candidate, classes, counts, paired=None):
        """Coverage on B0 errors and on GT objects that B0 covers less than half."""
        wrong = self.valid & (self.baseline != self.target)
        missed = ~self.baseline_found
        spatial_pixels = spatial & wrong
        candidate_pixels = candidate & wrong
        spatial_objects = self.count_pixels(spatial & self.valid)
        candidate_objects = self.count_pixels(candidate & self.valid)
        oracle_found = self.found((self.baseline == self.target) | candidate)
        for i, name in enumerate(classes):
            pixel_class = self.target == i
            object_class = (self.categories == i) & missed
            counts[name].update(
                wrong_pixels=int((wrong & pixel_class).sum()),
                covered_wrong_pixels=int((spatial_pixels & pixel_class).sum()),
                correct_candidate_wrong_pixels=int((candidate_pixels & pixel_class).sum()),
                missed_objects=int(object_class.sum()),
                missed_objects_spatial_any=int((object_class & (spatial_objects > 0)).sum()),
                missed_objects_candidate_any=int((object_class & (candidate_objects > 0)).sum()),
                missed_objects_candidate_half=int((object_class & (2 * candidate_objects >= self.sizes)).sum()),
                oracle_recoverable_objects=int((object_class & oracle_found).sum()),
            )
            if paired is not None:
                counts[name].update(paired_correct_candidate_wrong_pixels=int(
                    (paired & candidate_pixels & pixel_class).sum(),
                ))

    def changes(self, prediction, counts, objects_by_class, classes, owners=None):
        correct = prediction == self.target
        changed = (prediction != self.baseline) & self.valid
        found = self.found(correct)
        recovered = found & ~self.baseline_found
        lost = ~found & self.baseline_found
        added = changed & correct
        overwritten = changed & (self.baseline == self.target)
        counts.update(
            added_correct_pixels=int(added.sum()),
            new_wrong_pixels=int((changed & ~correct).sum()),
            overwritten_correct_pixels=int(overwritten.sum()),
            recovered_objects=int(recovered.sum()), lost_objects=int(lost.sum()),
            recovered_edge_objects=int((recovered & self.at_edge).sum()),
            lost_edge_objects=int((lost & self.at_edge).sum()),
        )
        added_by_class = np.bincount(self.target[added], minlength=len(classes))
        overwritten_by_class = np.bincount(self.target[overwritten], minlength=len(classes))
        for i, name in enumerate(classes):
            selected = self.categories == i
            objects_by_class[name].update(recovered=int((recovered & selected).sum()),
                                          lost=int((lost & selected).sum()),
                                          corrected_pixels=int(added_by_class[i]),
                                          overwritten_correct_pixels=int(overwritten_by_class[i]))
        if owners is not None:
            # Score only changed, labeled pixels. Ignore-only and no-op regions
            # have no evidence for acceptance quality under this annotation.
            occupied = owners >= 0
            total = np.bincount(owners[occupied])
            written = np.bincount(owners[changed & occupied], minlength=len(total))
            matched = np.bincount(owners[changed & occupied & correct], minlength=len(total))
            counts.update(written_regions=int((total > 0).sum()),
                          scored_regions=int((written > 0).sum()),
                          wrong_regions=int(((written > 0) & (2 * matched < written)).sum()))


def per_class(classes):
    return {name: Counter() for name in classes}
