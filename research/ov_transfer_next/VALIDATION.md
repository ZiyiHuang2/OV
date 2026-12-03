# Implementation acceptance (2026-12-03)

Base source: OV commit `ffbc555086f22a9d884c8bcf749c84077da7c0d7`. Ten reused core, encoder, data, inference, runner and decoder/protocol files were matched against their remote Git blob IDs. Only the sibling directory is added.

Environment: CPU PyTorch 2.7.1. `python -m unittest -v test_mseries`: 8/8 passed.

- All seven heads: four synthetic optimizer updates; no missing/nonfinite trainable gradients; weights change; category permutation consistency; vocabularies 1/7/35/41; strict save/load output parity.
- M02: perturbing the first-stage visual and text states changes later-stage states.
- M04: 22-channel raw matching evidence; scalar residual output follows 8-channel 4x-grid features.
- M06: masked prototypes do not affect prediction; prototype order is invariant.
- Text bank: ten templates reproduce existing normalized-then-average text feature construction with synthetic encoder.
- M05 tail-QV: after three updates, native reference remains bitwise unchanged in synthetic encoder while adapted output changes; frozen weights unchanged.
- Fixed-update runner: uninterrupted vs interrupted/resumed four updates yields identical head weights, including a partial batch and epoch transition.
- AnyUp: mock implementation checks class chunking, preserved multichannel feature payload, frozen backend, and passing gradients to trainable evidence layers. Actual AnyUp checkpoint not loaded.

Production-width synthetic tensors: DINO.txt width 1024, grid 24x24, source 35 classes, batch 1, output 384x384; all five new arms forward, cross-entropy backward, finite nonmissing gradients:

| Arm | Head trainable parameters |
|---|---:|
| M02 | 4,439,990 |
| M03 | 2,476,057 |
| M04 | 3,211,671 |
| M05 | 5,178,134 |
| M06 | 2,476,057 |

These are head-only parameter counts, with guided backend and frozen encoder. They are not segmentation metrics or GPU throughput. Formal 40K runs require the actual DINO.txt checkpoint, prepared GlobalRSOV95K/COCO manifests, and CUDA preflight (batch 8, full class vocabulary); AnyUp additionally requires its pinned weights/repository. No full-scale experiments claimed.

Historical regression suite: `test_transfer test_suite` — 16 passed, 2 skipped (real upstream DINO checkout not supplied).
