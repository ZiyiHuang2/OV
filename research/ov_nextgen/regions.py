"""Native label grid. Count semantic components, not instances or physical sizes."""
import numpy as np
from scipy import ndimage


def ratio(num, den):
    return num/den if den else None


class Regions:
    sizes = ("lt256", "256to1023", "ge1024")

    def __init__(self, classes, verified=None, min_pixels=1):
        self.classes = classes
        self.verified = verified
        self.min_pixels = min_pixels
        self.visited = set()
        self.counts = np.zeros((len(classes), 3, 5), dtype=np.float64)
        self.alarms = np.zeros((len(classes), 4), dtype=np.int64)

    def add(self, labels, pred, ignore, sid):
        y = labels.cpu().numpy()
        z = pred.cpu().numpy()
        selected = self.verified.get(sid, []) if self.verified is not None else []
        if not isinstance(selected, list) or not set(selected) <= set(self.classes):
            raise ValueError("Bad verified absent list")
        self.visited.add(sid)
        valid = y != ignore
        pixels = int(valid.sum())
        if not pixels:
            if selected:
                raise ValueError("All-ignore image cannot confirm absence")
            return
        n = len(self.classes)
        present = np.bincount(y[valid], minlength=n) > 0
        absent = ~present
        if self.verified is not None:
            absent = np.array([c in selected for c in self.classes])
            if (present & absent).any():
                raise ValueError("Verified absence contradicts GT")
        hist = np.bincount(z[valid], minlength=n)
        self.alarms[absent] += np.stack((np.ones_like(hist), hist >= self.min_pixels,
                                         hist, np.full_like(hist, pixels)), axis=1)[absent]
        for c in np.flatnonzero(present):
            components, num = ndimage.label(y == c)
            area = np.bincount(components.ravel())[1:]
            hits = np.bincount(components[z == c], minlength=num+1)[1:]
            bucket = np.digitize(area, [256, 1024])
            for i in range(3):
                subset = bucket == i
                a, h = area[subset], hits[subset]
                self.counts[c, i] += (len(h), (h == 0).sum(), a.sum(), h.sum(), (h/a).sum())

    def result(self):
        if self.verified is not None and set(self.verified)-self.visited:
            raise ValueError("Unknown verified IDs")
        def scales(rows):
            out = {}
            for size, row in zip(self.sizes, rows):
                n, missed, area, hits = map(int, row[:4])
                out[size] = dict(components=n, missed=missed, gt_pixels=area, correct_pixels=hits,
                                 missed_rate=ratio(missed, n), pixel_recall=ratio(hits, area),
                                 component_mean_recall=ratio(float(row[4]), n))
            return out

        def alarms(row):
            pairs, alarm, fp, valid = map(int, row)
            return dict(absent_pairs=pairs, alarm_pairs=alarm, fp_pixels=fp, valid_pixels=valid,
                        alarm_rate=ratio(alarm, pairs), pixel_fpr=ratio(fp, valid))

        return dict(components=dict(rule="GT_4connected_native_pixels_256_1024",
                                    pooled=scales(self.counts.sum(0)),
                                    per_class=dict(zip(self.classes, map(scales, self.counts)))),
                    joint_absence=dict(rule="verified" if self.verified is not None else "no_GT_on_valid_pixels",
                                       min_pixels=self.min_pixels, pooled=alarms(self.alarms.sum(0)),
                                       per_class=dict(zip(self.classes, map(alarms, self.alarms)))))
