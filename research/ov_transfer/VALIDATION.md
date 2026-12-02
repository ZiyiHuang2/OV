# Implementation acceptance (2026-12-02)

- **18 new unittest cases passed, no skips**, on Python 3.12 / PyTorch 2.5.1 CPU. DINOv3 upstream source at verified commit `6876159a11b4df116f30f667f8c9888617df0751` from a clean checkout.
- The tests iterate every one of the 17 base variants for matching initialization, four optimizer steps on synthetic features, parameter-group activity, evaluation and strictly equal state reload. They also exercise 1, 7, 15, and 23 classes; class permutation; raw token/text split with actual upstream small randomly initialized vision/text transformers; exact low-rank cosine; fully covered class-agnostic partitions; B02 and M combinations; Q/V-only delta update with masked-bias upstream blocks; identical continuous vs resumed CPU training; ignore labels, soft targets, metrics and slide/rotation reconstruction. Queue and summary tests use mock subprocess reports, not real server evaluation.
- **17/17 production-shaped head probes passed:** 1024-D, 24×24, 15 supervised source categories and 23-class forward, 256×256 output, batch 1, three AdamW updates with synthetic labels/features. T05 in this probe measures the head only; separate true-upstream small-backbone test covers Q/V.
- **26 historical combination-core tests passed** against the unchanged base source. SHA-256 equality was checked between the reused local copies and GitHub pinned base for `combination_core.py`, `semantic_exchange.py`, `isaid_protocol.py`, and `prepare_isaid.py`.
- Python 3.10 grammar parse passed; actual local interpreter was Python 3.12. Existing server environment still needs package/runtime check.

The parameter counts below are actual constructed heads (exclude base encoders and T05 Q/V deltas). Times, random losses and generated textures are not scientific results.

| Variant | Trainable head parameters |
|---|---:|
| A00 | 1,815,509 |
| A01 | 2,208,789 |
| A02 | 2,077,718 |
| A03 | 2,470,998 |
| A04 | 2,473,527 |
| A05-Fixed | 2,470,998 |
| A05-Dynamic | 2,605,031 |
| B01 | 1,818,039 |
| B02 | 2,473,528 |
| C-X01 | 1,898,326 |
| C-X02 | 1,898,326 |
| T01 | 1,815,509 |
| T02 | 1,815,509 |
| T03 | 1,815,509 |
| T04 | 1,815,509 |
| T05 | 1,815,509 |
| T06 | 1,815,509 |

T05 adds 4,194,304 dense Q/V-delta weights (2 × 2 × 1024 × 1024), on top of the common head; the original QKV weight, K and bias remain frozen.

**Not yet accepted:** real official weight files/head checkpoint keys and BPE, real iSAID input and target manifests, real 4090 peak memory/throughput, actual full training, external mIoU. The new queue requires a passed real-data preflight before main. CPU evidence must not be promoted to GPU/metric evidence.
