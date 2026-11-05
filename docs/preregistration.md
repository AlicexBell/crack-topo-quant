# Preregistration: quantization and connectivity of thin structures

Version 0.4. Commit date: set by Git history (see commit log).

This document fixes hypotheses, data, metrics, and decision criteria before any
evaluation on the test set. Earlier versions remain in Git history. Changes after
this version are recorded in docs/decisions.md with date and rationale.

## Research question

How much does post-training quantization (FP16, INT8) reduce the connectivity of
thin-structure segmentations beyond what mIoU and Dice indicate, and does the
divergence between FP32 and quantized outputs predict this loss at the level of
individual images, without annotations?

Contribution: an experimental characterization with a predictor test. We do not
propose a new topological metric or a new quantization method. If the predictor
fails, we analyze the failure cases before proposing alternatives, and only if the
data motivate them.

## Hypotheses

- H1: under INT8, a non-negligible share of test images with |ΔmIoU| < 1 point
  shows a clDice loss > 0.05.
- H2: the per-image Spearman correlation between divergence and |ΔclDice| on the
  test set is greater than 0.3 under INT8 (one-sided test, see decision criteria),
  and is lower under FP16.
- H3: at comparable mIoU loss, SegFormer-B0 shows greater topological degradation
  than the CNN under INT8.
- H4 (exploratory): at 1 bit, the clDice loss exceeds the INT8 loss even when the
  mIoU loss is comparable; the number of connected components grows more than mIoU
  drops.

These hypotheses are to be tested, not results.

## Data

- DeepCrack (primary): 537 RGB images with pixel-wise binary masks of thin, branching
  cracks, in the official folders train_img/ (300 images), train_lab/ (300 masks),
  test_img/ (237 images), test_lab/ (237 masks).
  License: CC BY 4.0, as stated on the dataset page. Verified on 6 November 2026.
  Source URL: https://github.com/yhlleo/DeepCrack.git.
- Test set: the official test folder (test_img/, test_lab/), unchanged, 237 image-mask pairs.
- Training and validation: the official train folder (300 pairs) is split into
  270 training images and 30 validation images. The validation selection uses seed 42
  and is saved as a file list in splits/deepcrack_val_v1.csv. DeepCrack provides no
  official validation split, so this selection is a choice made here, not a published split.
- Near-duplicate check: before the validation selection is frozen, a sample of training
  and test images is checked for near-duplicate surfaces or consecutive frames, and any
  near-duplicates are grouped so that they fall in the same subset. The check and its
  result are logged in docs/decisions.md.
- MDMCS, cracking class only (secondary): CC BY 4.0, citation required. Used to check
  generalization across crack datasets. Rare classes are not used. Its split is defined
  in a separate preregistration section before it is used.
- INT8 calibration: 150 images drawn from the 270 training images with seed 0, saved as
  a file list. Labels are not used. Disjoint from validation and test.
- EVD catheter dataset: not part of the main contribution. It enters only as an
  extension if images, ground truth, and logits or probabilities are obtained by
  10 December 2026. Otherwise it is future work.

## Models and training

- SegFormer-B0 (FP32, FP16, INT8 PTQ).
- U-Net with MobileNetV3 encoder (FP32, FP16, INT8 PTQ, 1-bit experiment). The U-Net
  is chosen over LRASPP because LRASPP's output is at about 1/8 resolution, which loses
  the fine detail needed for connectivity measurements.
- Training seeds: 0, 1, 2 for each model. Seeds are not independent, so the analysis
  uses bootstrap with resampling by image.
- Export to ONNX, with numerical verification against PyTorch before any quantization:
  on 20 fixed validation images, the maximum absolute difference between logits must be
  at most 1e-4, and the per-pixel argmax must agree in 100% of pixels. The result is
  saved in results/onnx_verification.json.
- FP16 and INT8 post-training static quantization (ONNX Runtime), calibrated on the
  set described above. Quantization parameters are fixed before test evaluation.
- QAT INT8 on the most degraded model only if time remains after the 1-bit experiment;
  otherwise it is future work.
- Hyperparameters: fixed in configs/ before training starts. The configuration file's
  commit hash is recorded in docs/decisions.md.

## 1-bit experiment (exploratory)

- Scope: U-Net with MobileNetV3 only. SegFormer is not binarized.
- Regime: binary weights, activations kept in FP32, straight-through estimator,
  initialized from the FP32 model and fine-tuned. Binary rather than ternary.
- Seeds: 0, 1, 2. If time is insufficient, a single seed is reported and the result is
  declared exploratory.
- Measures: mIoU, Dice, clDice, connected components, Euler number, per-image divergence.
  Latency and memory are not measured for 1 bit, because ONNX Runtime on CPU has no
  real 1-bit kernels.
- Analysis: the predictor is evaluated separately for each precision (FP16, INT8, 1 bit).
- Convergence criterion: relative change in validation loss below 0.01 for 5 consecutive
  epochs, with a maximum of 100 epochs.
- Completion gate: convergence by 15 December 2026. Otherwise the outcome is Case D.

## Metrics

- Standard: mIoU and Dice, the baseline this study tests.
- Topological: clDice, number of connected components, and Euler number in 2D
  (β0 − β1, an approximation, not persistent homology).
  - clDice is computed on binary masks using skeletonization, not the soft skeleton of
    Shit et al. (CVPR 2021). Values therefore differ from those reported in that paper
    and must not be compared with them directly.
- Label-free predictor: per-image divergence between FP32 and quantized outputs.
  - Definition: D_KL(P_FP32 ‖ P_q), averaged over pixels, computed on the two-class
    softmax probabilities (background, crack). Epsilon 1e-8 is added before taking logs.
  - Primary: averaged over all pixels in the image. This is the measure used for the
    decision.
  - Secondary (control): averaged only over pixels where FP32 or quantized predicts
    crack (probability > 0.5). Reported in full; it does not change the decision.
- Latency and memory: CPU proxy on the laptop, fixed thread count, for FP32, FP16, and
  INT8 only. Reported as a proxy.

## Analysis

- Per image: ΔclDice, Δcomponents, ΔEuler, ΔmIoU, ΔDice, divergence.
- Spearman correlation between divergence and |ΔclDice|, per precision, on the test
  set, compared with the |ΔmIoU| baseline on the same images.
- Partial correlation controlling for ΔmIoU.
- Bootstrap confidence intervals with resampling by image (one-sided for the decision,
  two-sided for reporting).
- Hypothesis checks: H1 and H3 as described above. H4 is exploratory.

## Decision criteria

Fixed before any test evaluation. The validation set is used only to check the pipeline,
estimate variability, and verify the positive control. Any parameter selected on
validation (for example, the epsilon or the crack-pixel threshold) must be reported.

- The predictor is valid under INT8 only if all three hold on the test set:
  1. The lower bound of the one-sided 95% bootstrap confidence interval for the
     Spearman correlation is above 0.3. The value 0.3 is the minimum correlation we
     would consider useful for label-free screening. It is a judgment fixed here, not
     an empirical threshold.
  2. The correlation with divergence exceeds the correlation with |ΔmIoU| on the same
     images, with a bootstrap confidence interval for the difference that excludes zero.
  3. The partial correlation between divergence and |ΔclDice|, controlling for ΔmIoU,
     has a lower confidence bound above zero.
- The point estimate of the Spearman correlation is reported in all cases. The value
  0.5 is reported as a descriptive reference, not as a decision threshold.
- If condition 3 fails, the conclusion is that divergence reflects only the overall
  loss of accuracy.
- The same criteria apply to FP16 and to 1 bit. Results are never pooled across
  precisions for the decision.

## Controls

- Positive control (prerequisite): INT4 per-channel symmetric post-training quantization
  of the weights, with FP32 activations, evaluated on the validation set. The mean loss
  in clDice must exceed 0.02, or the number of components must change on average. If
  neither holds, the measurement is not reliable and no conclusion about the main
  experiment is valid. The positive control is repeated with the same protocol before
  the test set is evaluated.
- Power control: at least 68 test images with topology relevant to the metrics, defined
  as ground-truth masks with at least two connected components. The number 68 comes from
  a normal approximation for a one-sided test with α = 0.05, power 0.80, and target
  correlation 0.3. Reported before any test analysis. If fewer images qualify, the result
  is reported as underpowered.

## Possible outcomes

- Case A: connectivity loss and a valid predictor.
- Case B: connectivity loss, invalid predictor (failure cases are analyzed).
- Case C: no measurable loss (null result, with power and positive controls).
- Case D: 1-bit experiment incomplete (training did not converge by the gate date).
  Reported with its reason.

All outcomes are reportable.

## Limitations (to declare in the paper)

- No real edge device: latency is a CPU proxy for FP32, FP16, and INT8; not measured
  for 1 bit.
- The divergence requires the FP32 reference model, so "label-free" means "without
  annotations", not "without a reference model".
- clDice is computed on binary skeletons, not soft skeletons, and is not directly
  comparable with published values.
- 2D topological metrics are approximate (components, Euler number), not persistent
  homology.
- Two crack datasets only. No generalization to underwater scenes or other domains.
- Small sample: the number of test images with topology relevant to the metrics may be
  below the power requirement.
- The validation set is carved from the training split, not an official split.
- The 1-bit experiment is on a single CNN architecture and is exploratory.