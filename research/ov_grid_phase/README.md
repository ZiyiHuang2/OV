# Grid phase in frozen A04-P10 segmentation

**Scope.** This is a two-view inference experiment with a small selection study.
It needs two existing heads and one frozen DINO.txt encoder. It uses the full
target vocabulary and takes no target labels in the model. The original M-series
training and evaluation entry points are unchanged.

## Question and design

Correctly positioned visual guidance can help a decoder at one image origin.
Does the correction follow a physical location when that location falls at a
different position inside a ViT patch? And if another view helps, which logits
need to change together?

For each input view `s`, share the four frozen ViT-L/16 feature maps between
Grouped42 (G) and COCO-Stuff41 (C). Both A04 heads compute their own adapted,
text-conditioned and anchored scores. Only G runs its guided decoder, seeded
by its **own** coarse scores and the original reference. The C decoder is
excluded from the resulting module.

- `B_s` averages the two 24×24 coarse maps after interpolation.
- `D_s` uses the G decoder's 96×96 residual. For each class and 4×4 block
  subtract `logsumexp(block) - log(16)` before interpolation. This removes
  a class-specific block offset. Mean exp is one inside each block. Class
  probabilities, predicted areas and final decisions can still change.
- `L_s = B_s + D_s`. All interpolations use bilinear pixel centers with
  `align_corners=False`. The unshifted view retains the original interpolate
  path for numerical parity.

Preprocess once at 384×384. Translate content down and right by `(s,s)` input
pixels with reflected top and left context. Sample the translated logits
directly at the original image's native pixel centers plus `s / 384` per
axis in unit coordinates. Do this independently on the two lattices. Never
resize GT. A translated view loses the bottom and right strips. Exclude those
view contributions from averages. The anchor covers every pixel.

### Model and controls

`GridPhaseA04(grouped, coco)(images, bank)["logits"]` is the selected
**0+8 two-view prototype**. It averages registered `L_0` and `L_8` wherever
both exist and returns `L_0` elsewhere. It costs two backbone passes. The
choice was made after looking at pilot data. Use `readouts` to test it against
the following controls from the same network.

| Readout | On shared support | Purpose |
|---|---|---|
| `base_s`, `local_s` | B_s, L_s | Local gain against each view's own base |
| `wrong_guide_s` | B_s + detail with both guides rolled 12 tokens on both axes | Break spatial correspondence inside the decoder only |
| `pair_detail_s` | B_0 + (D_0 + D_s)/2 | Change only detail |
| `pair_base_s` | (B_0 + B_s)/2 | Coarse-only ensemble |
| `pair_base_local0_s` | (B_0 + B_s)/2 + D_0 | Change only the base of L_0 |
| `pair_all_s` | (L_0 + L_s)/2 | Change both, s=8 or 16 |
| `mean_base`, `mean_detail`, `mean_base_local0`, `mean_all` | Same four contrasts over 0, 4, 8, 12 | Extra compute check, excluding 16 |

Use `net(images, bank, coarse_only=True)["logits"]` for the two-view
`pair_base_8` control. This skips the G decoder in both views and retains
the same registered coarse logits.

The 16-pixel displacement preserves patch phase. It changes the visible crop
more than 8 pixels. Both shifts affect the entire transformer and its positional
context. A difference between the two is a diagnostic of sensitivity, with
no unique causal attribution to the decoder. The wrong-guide control retains
the marginal features but creates a seam. It does not simulate a normal view.

## Run

Use Python 3.10, the [M-series dependencies](../ov_transfer_next/README.md),
PyTorch 2.5.1 and a clean DINOv3 checkout at
`6876159a11b4df116f30f667f8c9888617df0751`. Install the repository test
dependencies for pytest. Keep source bytes in LF, including on Windows
(`git -c core.autocrlf=false clone --branch codex/ov-grid-phase-v1 https://github.com/ZiyiHuang2/OV.git`).
From the OV root, run the CPU checks without weights.

```bash
python -m pytest -q research/ov_grid_phase research/ov_transfer_next/test_mseries.py
```

Create a private JSON mapping using the existing transfer manifest schema.
Choose the list of unique validation IDs before scoring. Replace the illustrative
paths and IDs. Relative paths are resolved from the working directory.

```json
{
  "example": {
    "manifest": "data/example/manifest.json",
    "ids": ["scene_001", "scene_002"]
  }
}
```

Set the environment variables to your local files. The runner expects eval
checkpoints from the named training sources, frozen encoders, the original
ten prompts, guided grid4 decoding and no descriptions. It checks encoder
hashes against both checkpoints, loads both heads strictly and checks the
M-series source hashes. The only permitted difference is one exact pair of
`next_core.py` hashes. The training tree additionally registered A00 and A03.
The A04 path is identical. The change is recorded in `run.json`.

```bash
python research/ov_grid_phase/run_phase.py \
  --dinov3 "$DINO_REPO" --backbone "$BACKBONE" --head "$DINOTXT_HEAD" --bpe "$BPE" \
  --grouped "$GROUPED_BEST" --coco "$COCO_BEST" \
  --datasets selected.json --output results/phase --device cpu
python research/ov_grid_phase/summarize_phase.py results/phase > phase_summary.csv
```

Use a new output path for each run. Add `--pairs-only` for the three views
0, 8 and 16 without guide perturbations or the four-view averages. The
runner computes all paired controls together. Calling the model directly
only computes 0 and 8. Inputs are BCHW RGB in [0,255]. Build the text bank
with `build_text_bank(net.encoder, classes)` from `ov_transfer_next/text_bank.py`.

## Measurement

Each dataset saves per-image GT-row confusion matrices, ordered IDs, content
digests and class names in `counts.npz`. Keep these private. `metrics.json`
has the dataset totals and counts for edge overlap. Summarize only completed
runs. The CSV uses percentages and equal weight per dataset, after pooling
each dataset's pixel counts. A blank cell indicates an unavailable measure.

- `full` uses all non-ignore pixels for complete predictions. `center`
  uses centers in [32,352) on both 384 axes for every variant.
- `miou` uses nonempty GT/prediction unions as in the existing evaluator.
  `gt_miou` fixes the class set to present GT classes for a sensitivity check.
  It can hide the cost of predicted-only categories. Inspect both.
- `edge_acc` and `interior_acc` partition the center. Edges start on both
  sides of horizontal or vertical changes between valid classes. Dilate
  with rectangular radii round(H/96), round(W/96) on the native mask.
- `edge_fix_jaccard` compares pixels corrected by L_s from its own B_s
  with those corrected at zero, on the same edge band. Pool intersection
  and union counts before division. Low overlap can reflect a change in
  which coarse predictions were wrong.

See [pilot and follow-up](RESULTS.md) for the bounded evidence and next test.
