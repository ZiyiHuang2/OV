# A04 grid-phase pilot and follow-up

**Decision.** Keep the two-view coarse-only control and the two-view local
predictor together. Do not invest in averaging detail alone or four-view
inference on this evidence. The change in coarse scores accounts for an
important part of the gain. There is no clear overall winner between the
two remaining variants.

## Design and provenance

- Reuse an existing diagnostic queue in six target domains. The pilot takes
  the first eight images per domain (48 images, commit `5860469`).
  After looking at the first five domains, select 0+8 joint fusion for
  follow-up. Keep 0+16 as an equal-pass control. No parameter fitting.
- Take the next eight where available, using all remaining samples for
  OpenEarthMap (1) and UAVid (2). These 35 images use `--pairs-only`
  at `be9fa48`. There is no overlap in image hashes between the stages.
  Earlier studies had used this queue. This is exploratory evidence and
  the domains have unequal sample sizes. A new benchmark split is needed.
- CPU FP32, PyTorch 2.5.1, six intra-op threads, whole images, the same
  ten templates and full target vocabularies. Both Grouped42 (step 33285,
  D4 augmentation) and COCO-Stuff41 (step 52225, no augmentation) are frozen
  A04-P10 evaluation checkpoints. The two training recipes differ in several
  ways. Neither their weights nor the private selection manifests are included.
- The first follow-up used three threads. Small count discrepancies with
  historical baselines prompted a rerun of all 35 with six. Results below
  use the matched run. Ordered IDs, image/mask digests, class order and the
  full-image per-sample confusion matrices of both zero-shift baselines were
  checked against earlier records. The final fast paths were also compared
  with the diagnostic counts on one real image per dataset.

| Checkpoint | SHA-256 |
|---|---|
| Grouped42 | `0423847a51cff1980ea58aaa7fd7da9cce4621c38fa6a17514916338fcaf7b9e` |
| COCO-Stuff41 | `02d96338031add2fd8bafd3671217c03ec367e2561fac286fe07487c605eb0f1` |

## Does 0+8 improve on one view and on 0+16?

Full-image mIoU in percent. The last two columns are percentage-point
differences from the joint 0+8 predictor to the indicated controls.
`union` follows the original evaluator. `gt_present` fixes the classes
to those with ground truth in the evaluated subset. Each domain gets equal
weight. The pooled row recomputes each domain from summed counts across
both stages. It includes the pilot and is descriptive.

| Stage | Rule | Single local | Coarse 0+8 | Joint 0+8 | Joint 0+16 | vs single | vs 0+16 |
|---|---|---:|---:|---:|---:|---:|---:|
| pilot | union | 41.266 | 42.628 | 43.215 | 41.464 | 1.949 | 1.751 |
| pilot | gt_present | 48.015 | 48.131 | 48.740 | 48.194 | 0.725 | 0.545 |
| follow | union | 29.818 | 30.457 | 30.450 | 29.910 | 0.632 | 0.540 |
| follow | gt_present | 38.915 | 38.794 | 39.165 | 38.956 | 0.250 | 0.209 |
| pooled | union | 38.906 | 40.463 | 40.139 | 39.042 | 1.233 | 1.097 |
| pooled | gt_present | 45.589 | 45.830 | 46.215 | 45.655 | 0.626 | 0.560 |

Joint 0+8 beats single-view local on three of six follow-up domains
(WHDLD, DLRSD, UAVid). It loses on LoveDA, OpenEarthMap and iSAID.
Excluding DLRSD shrinks the mean union improvement to about 0.13 points.
The pilot's four-view joint mean was 43.157 against 43.215 for two views.
These numbers do not justify more passes.

## Where does the difference come from?

Full-image pooled union mIoU. The symbols follow [the model definition](README.md).
D-only keeps the original coarse scores. B-only keeps the original detail.
Coarse 0+8 omits the decoder altogether. Both joint columns register and
average each view's own complete local prediction.

| Domain | Images | B0 | L0 | D-only 8 | Coarse 0+8 | B-only 8 | Joint 0+8 | Joint 0+16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WHDLD | 16 | 35.707 | 36.288 | 36.276 | 36.934 | 37.560 | 37.562 | 37.251 |
| DLRSD | 16 | 33.658 | 34.041 | 33.972 | 34.865 | 34.928 | 35.172 | 34.570 |
| LoveDA | 16 | 34.342 | 35.018 | 34.865 | 34.527 | 34.773 | 35.041 | 34.778 |
| OpenEarthMap | 9 | 33.703 | 34.370 | 34.451 | 34.623 | 34.898 | 35.284 | 34.572 |
| iSAID | 16 | 61.052 | 52.849 | 56.358 | 61.241 | 52.397 | 56.576 | 52.110 |
| UAVid | 10 | 40.006 | 40.872 | 40.751 | 40.589 | 41.022 | 41.200 | 40.973 |
| Equal mean | 83 | 39.745 | 38.906 | 39.446 | 40.463 | 39.263 | 40.139 | 39.042 |

The pooled joint predictor beats the paired coarse-only control on five
domains, yet loses on the equal mean. iSAID explains the sign reversal.
On its 16 images, GT contains nine classes. Coarse 0+8 has 13 nonempty
unions. Joint 0+8 adds a single false-positive helicopter pixel and thereby
a fourteenth class. Present-class mIoU also falls, from 88.46 to 88.01.
The denominator accounts for much of the gap, and real class confusion
still matters. Keep all false positives in the primary score.

At fixed GT support, averaging detail while holding B0 fixed reduces
full-image mean mIoU in both stages. With the averaged base it helps in
both. The interaction
`joint - B-only - D-only + L0` is about +0.52 points on the pilot and
+0.26 on follow-up using present classes. This describes non-additivity
of decisions and metrics. It cannot prove a learned coupling between heads.

## Do the same corrected edge pixels survive translation?

Pilot, common center. The first two differences use present-class mIoU.
The last column is the Jaccard percentage between the fixes at origin 0
and at s, relative to each view's own coarse errors.

| Shift on both axes | Local minus own base | Local minus wrong guide | Edge-fix overlap |
|---:|---:|---:|---:|
| 0 | +0.842 | +1.917 | 100.00 |
| 4 | +0.826 | +1.805 | 8.18 |
| 8 | +0.868 | +1.765 | 3.34 |
| 12 | +0.901 | +1.825 | 8.74 |
| 16 | +0.815 | +1.706 | 47.14 |

The average local gain persists as the corrected locations change sharply.
At a whole-patch displacement the overlap recovers substantially. Coarse
error sets, crop context, interpolation and phase all change. This does
not isolate a decoder defect.

## Next experiment

Use an independent scene split. Apply separate x and y shifts and their
negatives. Keep a common valid interior, intersect the two views' coarse
error sets, and compare D0 with the registered D8 on the **same** fixed base
and the same pixels. Include a control that resamples a single frozen grid
without re-encoding. If the overlap gap disappears after conditioning,
prioritize coarse-view coverage. If it persists beyond the resampling control,
test supervision for cross-view consistency of local corrections. Do not fit
a per-domain switch on these data.
