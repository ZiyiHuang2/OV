"""One Bernoulli decision per query. Thresholds are supplied before evaluation."""
import hashlib
import math
import torch
from torch.utils.data import DataLoader

from base import legacy, read
from detail_metrics import MarginAudit
from intervene import intervene
from regions import Regions


def ratio(a, b):
    return a/b if b else None


class BinaryQueries:
    def __init__(self, names, threshold, min_pixels=1, verified=None):
        if not 0 < threshold < 1 or min_pixels < 1:
            raise ValueError("Invalid binary decision rule")
        self.names = names
        self.threshold = threshold
        self.cut = math.log(threshold/(1-threshold))
        self.min_pixels = min_pixels
        self.verified = verified
        self.rows = torch.zeros(len(names), 9, dtype=torch.long)
        self.ignored_images = 0
        self.visited = set()

    def add(self, logits, label, ignore, sid):
        if logits.shape != (len(self.names), *label.shape):
            raise ValueError("Label/logit shape mismatch")
        valid = label != ignore
        selected = self.verified.get(sid, []) if self.verified is not None else []
        if not isinstance(selected, list) or not set(selected) <= set(self.names):
            raise ValueError("Bad absent class names")
        self.visited.add(sid)
        if not valid.any():
            if selected:
                raise ValueError("Cannot verify absence on an all-ignore image")
            self.ignored_images += 1
            return
        y = label[valid]
        count = torch.bincount(y, minlength=len(self.names))
        pred = logits[:, valid] >= self.cut
        predicted = pred.sum(1)
        tp = torch.bincount(y[pred.gather(0, y[None])[0]], minlength=len(self.names))
        present = count > 0
        absent = ~present
        if self.verified is not None:
            absent = torch.tensor([name in selected for name in self.names], device=y.device)
            if (present & absent).any():
                raise ValueError(f"Absent list contradicts GT for {sid}")
        self.rows += torch.stack((present.long(), tp, (predicted-tp)*present, count-tp,
                                  absent.long(), absent*(predicted >= self.min_pixels),
                                  predicted*absent, absent*len(y), present*(predicted >= self.min_pixels)
                                  ), dim=1).cpu()

    def result(self):
        if self.verified is not None and set(self.verified)-self.visited:
            raise ValueError("Unknown IDs in verified absent list (check evaluation subset)")
        def one(row):
            pos, tp, fp, fn, neg, alarm, area, total, det = row
            return dict(present_pairs=pos, tp=tp, fp_on_present=fp, fn=fn,
                        iou=ratio(tp, tp+fp+fn), precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                        absent_pairs=neg, false_alarm_pairs=alarm, false_alarm_rate=ratio(alarm, neg),
                        absent_fp_pixels=area, absent_valid_pixels=total,
                        absent_pixel_fpr=ratio(area, total), predicted_on_present_pairs=det)
        per = {k:one(v) for k, v in zip(self.names, self.rows.tolist())}
        macro = {}
        for key in ("iou", "precision", "recall", "false_alarm_rate", "absent_pixel_fpr"):
            values = [r[key] for r in per.values() if r[key] is not None]
            macro[key] = {"mean":ratio(sum(values), len(values)), "classes":len(values)}
        return dict(threshold=self.threshold, min_alarm_pixels=self.min_pixels,
                    absence="verified_pairs" if self.verified is not None else "no_GT_on_valid_pixels",
                    ignored_images=self.ignored_images, per_class=per, macro=macro,
                    micro=one(self.rows.sum(0).tolist()))


def boundary_band(y, valid):
    """GT transitions with valid endpoints, then one pixel Chebyshev dilation."""
    band = torch.zeros_like(valid)
    for axis in (0, 1):
        a, b = [slice(None)]*2, [slice(None)]*2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        a, b = tuple(a), tuple(b)
        diff = valid[a] & valid[b] & (y[a] != y[b])
        band[a] |= diff
        band[b] |= diff
    return (torch.nn.functional.max_pool2d(band[None, None].float(), 3, 1, 1)[0, 0] > 0) & valid


@torch.no_grad()
def evaluate_queries(model, data, text, device, a, arm):
    verified = read(a.absent) if a.absent else None
    if a.absent and not isinstance(verified, dict):
        raise ValueError("Expected sample_id -> absent class list")
    query = None
    if a.binary_threshold is not None:
        query = BinaryQueries(data.classes, a.binary_threshold, a.min_alarm_pixels, verified)
    regions = Regions(data.classes, verified, a.min_alarm_pixels)
    audit = MarginAudit() if a.detail_audit else None

    def infer(image):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=a.precision == "bf16"):
            return legacy.infer_multiview(model, image, text, mode=a.mode, fraction=a.fraction,
                                          max_window=a.window, max_stride=a.stride, rotations=a.rotations)[0]

    k = len(text)
    cm = torch.zeros(k, k, device=device, dtype=torch.long)
    band_cm = torch.zeros_like(cm)
    ids, digests = hashlib.sha256(), hashlib.sha256()
    for im, labels, sid, sha in DataLoader(data, batch_size=1, num_workers=a.workers):
        y = labels[0].to(device)
        image = im.to(device)
        z = infer(image)
        if not torch.isfinite(z).all():
            raise FloatingPointError("Nonfinite query scores")
        if query:
            query.add(z, y, data.ignore, sid[0])
        valid = y != data.ignore
        pred = z.argmax(0)
        regions.add(labels[0], pred, data.ignore, sid[0])
        ids_map = k*y+pred
        if audit:
            # Host staging prevents doubling resident full-resolution GPU logits.
            after = z.cpu()
            del z
            with intervene(model, arm, "no-detail"):
                before = infer(image).cpu()
            audit.add(before[None], after[None], labels, data.ignore)
            del before, after
        else:
            del z
        band = boundary_band(y, valid)
        cm += torch.bincount(ids_map[valid], minlength=k*k).view(k, k)
        band_cm += torch.bincount(ids_map[band], minlength=k*k).view(k, k)
        ids.update((sid[0]+"\n").encode())
        digests.update(bytes.fromhex(sha[0]))
    edge = legacy.metrics(band_cm.cpu(), data.classes)
    interior = legacy.metrics((cm-band_cm).cpu(), data.classes)
    extra = regions.result()
    if query:
        extra["binary"] = query.result()
    if audit:
        extra["detail_audit"] = audit.result()
    return dict(legacy.metrics(cm.cpu(), data.classes), **extra,
                gt_band_rule="valid_4connected_transitions_dilate_1px_chebyshev",
                gt_band=edge, interior=interior,
                absent_sha256=legacy.sha256_file(a.absent) if a.absent else None,
                images=len(data), mode=a.mode, rotations=list(a.rotations), window=a.window,
                fraction=a.fraction, stride=a.stride, manifest_sha256=data.manifest_sha256,
                ordered_ids_sha256=ids.hexdigest(), target_data_sha256=digests.hexdigest(),
                vocab_sha256=data.vocab_sha256)
