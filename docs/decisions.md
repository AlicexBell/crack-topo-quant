# Decision log

Dated record of project decisions. Each entry states what was decided, why, and
whether it was made before or after seeing test results. Entries are never deleted;
if a decision changes, add a new entry that refers to the earlier one.

No test-set results exist yet for any entry below.

---

## 2026-11-05: scope v4

- **Decided:** research question, hypotheses H1–H4, and contribution as an
  experimental characterization with a predictor test. 1-bit experiment is exploratory.
- **Reason:** scope v3 left the predictor criteria undefined.
- **Before results:** yes.

## 2026-11-05: EVD catheter

- **Decided:** EVD enters only as an extension if data arrive by 10 December 2026;
  otherwise future work.
- **Reason:** avoid a dataset of uncertain access becoming a main contribution late.
- **Before results:** yes.

## 2026-11-05: base technical choices

- **Decided:** U-Net with MobileNetV3 encoder (not LRASPP); split seed 42; training
  seeds 0, 1, 2; INT8 calibration on 150 training images (seed 0); MDMCS cracking class only.
- **Reason:** LRASPP outputs at about 1/8 resolution, too coarse for thin cracks.
- **Before results:** yes.

## 2026-11-05: divergence definition

- **Decided:** D_KL(P_FP32 ‖ P_q), pixel-averaged, epsilon 1e-8, two-class softmax.
  Primary: all pixels. Secondary (control only): pixels with crack probability > 0.5.
- **Reason:** L2 on logits depends on scale; all-pixel averages may be dominated by background.
- **Before results:** yes.

## 2026-11-06: validation split and single decision rule

- **Decided:** DeepCrack has no official validation set, so 30 training images are
  selected with seed 42. One decision rule on the test set: lower bound of the one-sided
  95% bootstrap CI for Spearman above 0.3.
- **Reason:** the previous rule relied on validation CIs too wide for 30 images and mixed
  two decisions. The 0.3 value is a fixed judgment of minimum useful correlation, not an empirical threshold.
- **Correction:** v0.2 stated 270/30/237 as official; verified counts are 300 train and 237 test.
- **Before results:** yes.

## 2026-11-06: 1-bit regime

- **Decided:** binary weights, FP32 activations, STE, initialized from FP32 and fine-tuned.
  Convergence: relative validation-loss change below 0.01 for 5 epochs, max 100 epochs,
  gate 15 December 2026.
- **Reason:** FP32 initialization lowers the risk of non-convergence before the deadline.
- **Before results:** yes.

## 2026-11-06: license and dataset counts

- **Decided:** DeepCrack under CC BY 4.0, verified 6 November 2026. Train: 300 pairs;
  test: 237 pairs.
- **Reason:** counts taken from the folders.
- **Before results:** yes.
- **Pending:** official page URL.

## 2026-11-06: power and positive control

- **Decided:** power control requires at least 68 test images with two or more connected
  components in the ground truth. Positive control: INT4 per-channel weight quantization,
  validated on the validation set, with clDice loss above 0.02.
- **Reason:** 68 comes from a normal approximation (one-sided α = 0.05, power 0.80,
  target correlation 0.3), to be checked with a statistician. The positive control shows
  whether the metric is sensitive to connectivity loss at all.
- **Before results:** yes.
- **Pending:** count test images meeting the criterion; if fewer than 68, report as underpowered.

## 2026-11-06: near-duplicate check

- **Decided:** before freezing the validation split, check train and test for near-duplicates;
  duplicate groups stay in the same subset.
- **Outcome:** [to record after the check].
- **Before results:** yes.

## 2026-11-30: scope v0.5 alignment, dataset audit, and near-duplicate check

- **Decided:** Align preregistration to Project Charter v0.5: DeepCrack only (MDMCS and 1-bit regime removed from main scope), primary target L_i = max(0, clDice_FP32 - clDice_INT8) with |ΔclDice| secondary, and primary predictor JSD (with KL as sensitivity analysis).
- **Dataset & Near-Duplicate Outcome:** Verified 300 training pairs (544x384) and 237 test pairs (544x384 and 384x544) from Kaggle DeepCrack (CC BY 4.0), binary masks {0, 255}, 0 corrupted/empty masks. 64-bit dHash check (Hamming <= 4) found 0 within-train near-duplicates and 0 train-vs-test overlaps. Frozen splits generated in `data/splits/` (`deepcrack_train_v1.csv`: 270, `deepcrack_val_v1.csv`: 30 with seed 42, `deepcrack_calib_150.csv`: 150 with seed 0, `deepcrack_test.csv`: 237).
- **Before results:** yes.

## 2026-11-30: preregistration v0.5 and configuration freeze commit

- **Decided:** Froze `docs/preregistration.md` (v0.5), `configs/unet.yaml`, `configs/segformer.yaml`, and the verified pipeline code at Git commit `95240be` prior to starting epoch 1 of FP32 training.
- **Reason:** Ensure all hyperparameters, dataset splits, and evaluation criteria are immutably recorded before seeing any training or test results.
- **Before results:** yes.