# Preregistration: quantization and connectivity of thin structures

Version 0.1, draft. Commit date: [05.11.2026]

This document fixes hypotheses, data, metrics, and decision criteria before any
evaluation on the test set. Later changes are recorded in docs/decisions.md
with date and rationale, without overwriting this version.

## Research question

How much does post-training quantization (FP16, INT8) reduce the connectivity of
thin-structure segmentations beyond what mIoU and Dice indicate, and does the
divergence between FP32 and quantized outputs predict this loss at the level of
individual images, without annotations?

## Hypotheses

- H1: under INT8, a non-negligible share of images with |ΔmIoU| < 1 point shows
  a clDice loss > 0.05.
- H2: the per-image Spearman correlation between divergence and |ΔclDice| exceeds
  0.5 under INT8 and is lower under FP16. The 0.5 threshold is provisional and
  will be confirmed on the validation set (see decision criteria).
- H3: at comparable mIoU loss, SegFormer-B0 shows greater topological degradation
  than the CNN under INT8.

These hypotheses are to be tested, not results.

## Data

- DeepCrack (primary): 537 RGB images with pixel-wise masks. License: [TO VERIFY
  on the official page before use].
- MDMCS, cracking class only (secondary): CC BY 4.0, citation required. Used to
  check generalization across crack datasets.
- Split: fixed, generated from seed [TO SET] and saved in splits/. No overlap
  between train, validation, and test.
- INT8 calibration: separate set, disjoint from test. Size: [TO DECIDE].

## Models and training

- SegFormer-B0 and a U-Net with MobileNetV3 encoder ([TO DECIDE: U-Net MobileNetV3 or LRASPP]).
- Three seeds per model. Seeds are not independent: analysis uses bootstrap
  with clustering by image.
- Hyperparameters: [TO LIST in configs/].

## Metrics

- Standard: mIoU, Dice.
- Topological: clDice (Shit et al., CVPR 2021), number of connected components,
  Euler number in 2D (approximation, not persistent homology).
- Label-free predictor: per-image divergence between FP32 and quantized
  probability outputs. Exact definition: [TO DECIDE: pixel-averaged KL or L2 on logits].

## Decision criteria

Fixed on the validation set before testing.

- The predictor is considered valid only if all of the following hold: Spearman
  above threshold [0.5, TO CONFIRM], a bootstrap confidence interval that does
  not approach zero, and superiority over the |ΔmIoU| baseline even after
  controlling for ΔmIoU.
- If the correlation disappears after controlling for ΔmIoU, the conclusion is
  that divergence reflects only the overall loss of accuracy.

## Controls

- Positive control: aggressive quantization (INT4 or weight noise) must degrade
  clDice or the number of components. If it does not, the measurement is not
  reliable and no conclusion about the main experiment is valid.
- Power control: number of test images with relevant topology.

## Possible outcomes

- Case A: connectivity loss and a valid predictor.
- Case B: connectivity loss, invalid predictor (failure cases are analyzed).
- Case C: no measurable loss (null result, with power and positive controls).

All three outcomes are reportable.