# M-series v2 — progressive image–text interaction and multi-dimensional prediction

**Research implementation, not an empirical claim.** This sibling directory uses the existing audited DINO.txt dense readout, source-manifest format, class-independent region evidence and decoder stages from `research/ov_transfer`. All old configs and checkpoints remain untouched. New names are scoped to this runner; old `M02` composition is not the new M02.

## Candidate arms

| Arm | Implementation |
|---|---|
| A04-P10 | Exact A04 head; common ten-template text representation |
| M01-P10 | Existing A04 + C-X01 composition; new prompt/data recipe only (do not replace the running historical M01) |
| M02 | Four successive bidirectional state-update stages; current raw layer + previous visual state + previous text state; original text always available; A04 score anchor and old decoder |
| M03 | A04 + B02 class-agnostic, multi-threshold Patch/Region evidence; reuse existing region partition and readout |
| M04 | A04 bidirectional head, independent groupwise learnable similarities on four raw layers and adapted visual state, native and adapted scalar evidence, serial spatial/class aggregation, high-dimensional decoder |
| M05 | M02 + M04, with bounded native similarity bias in both directional attention moves; no hard routing or region/prototype branch |
| M06 | A04 + independently encoded prompt/description prototypes; per-patch soft pooling over each class's prototypes before the native anchor |

M04/M05 form 22 raw evidence channels per patch/class (independent pre-gate adaptive and native scores plus four subspace scores for each of five visual representations). The A04 gate is used separately as the coarse residual seed; the high-dimensional aggregator never loses either scalar evidence path even if the gate saturates. The high-dimensional representation is aggregated at patch resolution, refined and upsampled **before** final scalar residual readout. `--decode-resolution grid4` (default) reuses the previous image-guided decoder stages up to 4x grid resolution. Recommended first high-resolution candidate for M04/M05: `--decode-resolution full --upsampler guided`. It preserves eight feature channels after the 4x-grid stages, interpolates them to the encoder input resolution, learns a class-shared RGB-guided multichannel refinement there, and only then reads out scalar residuals. It computes RGB guidance once per image and uses class chunks with activation recomputation during training. At size 384, readout is 384×384 instead of 96×96. External images can still require a final resize to their original resolution.

Use `--upsampler anyup` for the actual frozen official AnyUp backend with a locally pinned checkout and weights. It receives the full 32-channel aggregate and outputs either 4x-grid or full encoder-input resolution depending on `--decode-resolution`. It repeats image guidance across class chunks; activation recomputation limits retained feature activations but does not eliminate repeated work. Both options require full-vocabulary CUDA preflight at the intended batch. AnyUp is an explicit experiment, never an automatic fallback; no performance superiority is claimed.

## Prompt contract

Default `cafe10` is exactly the ten short wrapper templates in CAFe-DINO Appendix Table 8 ([paper](https://arxiv.org/html/2605.03175v1)); each dense text embedding is L2 normalized before template mean, then class mean normalized (our existing DINO.txt practice, not a claim of reproducing CAFe-DINO's averaging code). `single` is available for a named comparison. Both training and transfer default to the same template set. M06 keeps individual prototypes and requires a fixed class-name-to-description-list JSON for formal training/evaluation (at least two distinct non-generic descriptions per class, validated against each active vocabulary; the file hash must match at evaluation). Build a union bank using the actual source and evaluation class names before training, without inspecting target masks or tuning descriptions against target performance. `descriptions.example.json` illustrates syntax only, not the complete benchmark bank. Restricted smoke runs may use templates alone. Extra descriptions do not change the generic original anchor. No automatic dataset-dependent prompt choice.

## Training & evaluation

Use prepared GlobalRSOV95K first (official split and taxonomy), COCO-Stuff 41 for representative parallel runs. Convert source data to the existing manifest format: `train`, `val` arrays of sample_id/file_name/sem_seg_file_name, `train_classes`, `test_classes` JSON paths, `ignore_label`. Masks contain continuous zero-based valid IDs and the declared ignore ID. Do not treat unannotated classes as supervised negatives. The code checks source and target file-path separation; it does not claim deduplication of copied images. Preparing/validating official dataset manifests and checkpoints is a server task.

Default: 40,000 optimizer updates, batch 8, size 384, seed 42, AdamW head LR 2e-4, WD .01, warmup 300 then existing cosine decay, clipping 1.0. Epochs follow actual source size; budget is not tied to image count. Data are resized to the selected training shape for batching (bilinear RGB, nearest label). Optional `--augment d4` applies the same random rotation/reflection to image and mask; the RNG is restored exactly. Optional `--precision bf16` uses CUDA autocast (requires supported GPU), computes CE and new score interpolation in FP32, and leaves legacy task heads in FP32 for dtype compatibility; default FP32. Do not change precision/augmentation between matched formal runs without recording it. Existing direct-transfer whole/sliding/four-direction inference and confusion-matrix mIoU/precision/recall are reused; no new evaluation method. Keep target suite and official splits as already used.

`--tune frozen` by default; optional `--tune tail-qv` on M02/M04/M05/M06 applies trainable Q/V deltas to the final two visual blocks. The original dense native reference is recomputed with those deltas bypassed and frozen weights intact (same weight copy, second forward, not the proposed shared-prefix optimization). Tail LR 1e-5. Text tower remains frozen. A04-P10/M01-P10/M03 retain the historical frozen behavior.

The runner saves atomic latest resume state, immutable-by-step evaluation snapshots under `checkpoints/step-XXXXXXX.pt` every `--eval-every` updates (default 10,000) and at requested stop, final checkpoint, source/weight/code/prompt identities, loss and update counts. Exact resume checks metadata and restores optimizer, sample order, cursor and RNG. Evaluation refuses restricted smoke weights with unrestricted targets. Schema v2-2 is intentionally incompatible with v2-1; preserve the original commit for any prior checkpoint.

For a fixed 80K cosine schedule with a 40K decision point, start with `--steps 80000 --max-steps 40000`; continue with `--steps 80000 --resume` and remove the stop limit. This is exact continuation. If a completed 40K run merits longer training, invoke `--steps 80000 --resume --extend --extend-lr-scale .5` with all other training recipe settings identical. The optimizer, sample cursor and RNG continue; a new explicitly recorded cosine LR phase starts at a scaled base LR (not equivalent to a single 80K schedule). Existing 40K snapshots are retained. For interruption within that new phase use plain `--resume`, without `--extend`. Resolution/tuning/other recipe changes require a separate run, not a mislabeled exact resume. No target evaluation chooses the training checkpoint. A smoke test intentionally uses `--limit` and `--steps 3`; it cannot replace formal training.

### Commands (paths are placeholders supplied by server operator)

```bash
cd research/ov_transfer_next
COMMON=(--source-name GlobalRSOV95K --source-manifest "$RS_MANIFEST"
  --dinov3-repo "$DINO_REPO" --backbone "$DINO_BACKBONE" --head "$DINO_HEAD" --bpe "$DINO_BPE"
  --backbone-sha256 "$DINO_BACKBONE_SHA" --head-sha256 "$DINO_HEAD_SHA" --bpe-sha256 "$DINO_BPE_SHA"
  --device cuda:0 --size 384 --prompt-set cafe10)
python run_mseries.py train "${COMMON[@]}" --arm M05 --decode-resolution full --precision bf16 --output "$RUN/preflight/M05" --steps 3 --limit 24
python run_mseries.py train "${COMMON[@]}" --arm M05 --decode-resolution full --precision bf16 --output "$RUN/formal/M05" --steps 40000
python run_mseries.py eval "${COMMON[@]}" --decode-resolution full --checkpoint "$RUN/formal/M05/final.pt" \
  --manifest "$TARGET_MANIFEST" --dataset-name "$TARGET_NAME" --output "$RUN/eval/M05/$TARGET_NAME"
```

If BF16 is unsupported use FP32 instead and preflight the intended recipe. For M04/M05 with AnyUp, add the same backend and resolution flags to train and eval:
`--upsampler anyup --anyup-repo <checkout> --anyup-commit <40-hex-commit> --anyup-weights <anyup_paper.pth> --anyup-sha256 <64-hex-SHA256>`. Official source: https://github.com/wimmerth/anyup. Local normalizations follow the documented ImageNet-RGB convention. No network weight downloads are hidden in the model. Real AnyUp CUDA/gradient preflight is mandatory.

Priority: in parallel launch A04-P10, M02, M03, M04 and M05 on GlobalRSOV95K; M06 in parallel once the full description bank is prepared, then A04/M05 on COCO-Stuff 41 and M05 tail-QV (and AnyUp when locally available). Preserve any ongoing historical jobs and their configs. No new H1/H2 training, no all-model × all-dataset Cartesian product.

## Acceptance

`python -m unittest -v test_mseries` exercises all variants, backward updates, class reordering, vocabularies 1/7/35/41, save/reload, actual progressive state propagation, independent pre-gate evidence under a saturated gate, high-dimensional full-resolution readout, CPU BF16 autocast, prototype masks/coverage, aligned augmentation, synthetic native reference under Q/V updates, exact train resume/extended phase continuation, and the AnyUp interface with a mock. Real DINO.txt and AnyUp checkpoints/GPU, official dataset preparation, 40K training and measured transfer metrics are **not** validated by these CPU tests.
