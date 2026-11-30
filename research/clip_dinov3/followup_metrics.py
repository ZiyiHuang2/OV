"""Ignore-aware scoring and connected-component diagnostics for B0 follow-up."""
from collections import Counter

import numpy as np
from scipy import ndimage


CONNECTIVITY = np.ones((3, 3), dtype=bool)


class Confusion:
    def __init__(self, classes, seen):
        self.classes = tuple(classes)
        self.seen = set(seen)
        self.matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)

    def add(self, truth, prediction):
        k = len(self.classes)
        self.matrix += np.bincount(truth * k + prediction, minlength=k * k).reshape(k, k)

    def report(self):
        correct = self.matrix.diagonal()
        union = self.matrix.sum(0) + self.matrix.sum(1) - correct
        iou = {name: float(100 * correct[i] / union[i]) if union[i] else None
               for i, name in enumerate(self.classes)}

        def mean(names):
            values = [iou[name] for name in names if iou[name] is not None]
            return sum(values) / len(values) if values else None

        seen = mean(name for name in self.classes if name in self.seen)
        held = mean(name for name in self.classes if name not in self.seen)
        harmonic = None
        if seen is not None and held is not None:
            harmonic = 2 * seen * held / (seen + held) if seen + held else 0.
        return {"miou_percent": mean(self.classes), "seen_miou_percent": seen,
                "held_miou_percent": held, "hiou_percent": harmonic,
                "class_iou_percent": iou, "confusion": self.matrix.tolist()}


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

    def changes(self, prediction, counts, objects_by_class, classes, owners=None):
        correct = prediction == self.target
        changed = (prediction != self.baseline) & self.valid
        found = self.found(correct)
        recovered = found & ~self.baseline_found
        lost = ~found & self.baseline_found
        counts.update(
            added_correct_pixels=int((changed & correct).sum()),
            new_wrong_pixels=int((changed & ~correct).sum()),
            overwritten_correct_pixels=int((changed & (self.baseline == self.target)).sum()),
            recovered_objects=int(recovered.sum()), lost_objects=int(lost.sum()),
            recovered_edge_objects=int((recovered & self.at_edge).sum()),
            lost_edge_objects=int((lost & self.at_edge).sum()),
        )
        for i, name in enumerate(classes):
            selected = self.categories == i
            objects_by_class[name].update(recovered=int((recovered & selected).sum()),
                                          lost=int((lost & selected).sum()))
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
