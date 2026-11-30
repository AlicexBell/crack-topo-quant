# Preregistration – Topology-Aware Quantization Fragility (v0.5)

Version 0.5. Commit date: set by Git history.
This document fixes hypotheses, data, metrics, and decision criteria before any evaluation on the test set. Changes after this version are recorded in `docs/decisions.md` with date and rationale.

## 1. Research Question & Contribution
- **Research question:** How much does post-training quantization (FP16 and INT8) reduce the connectivity of thin-structure segmentations beyond what mIoU and Dice show, and does the per-image divergence between FP32 and quantized outputs predict this loss without ground truth?
- **Contribution & scope:** Experimental characterization with a label-free predictor test on DeepCrack using U-Net (MobileNetV3 encoder) and SegFormer-B0 in FP32, FP16, and INT8 PTQ. No new topological metric or quantization algorithm is proposed.

## 2. Dataset & Frozen Splits
- **Dataset:** DeepCrack Dataset (300 training pairs, 237 test pairs)
- **Source URL:** https://www.kaggle.com/datasets/rukiyeaydn/deepcrack-dataset
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Verification Date:** 2026-11-30
- **Reference Paper:** Liu et al., *"DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation"*, Neurocomputing, 2019.
- **Frozen splits (`data/splits/`):**
  - `deepcrack_train_v1.csv`: 270 training images.
  - `deepcrack_val_v1.csv`: 30 validation images selected with `seed=42` (0 near-duplicates detected).
  - `deepcrack_calib_150.csv`: 150 training images selected with `seed=0` for static INT8 calibration (disjoint from validation and test).
  - `deepcrack_test.csv`: 237 official test images.

## 3. Models, Training & Export
- **Architectures:** U-Net with MobileNetV3 encoder (`timm-mobilenetv3_large_100`) and SegFormer-B0 (`nvidia/mit-b0`).
- **Training seeds:** `0, 1, 2` (starting with primary `seed=0`). Hyperparameters fixed in `configs/unet.yaml` and `configs/segformer.yaml`.
- **ONNX export & verification:** Exported to ONNX FP32 and verified against PyTorch on 20 fixed validation images (`max_abs_diff <= 1e-4` and 100% per-pixel `argmax` agreement), saved in `results/onnx_verification.json`.
- **Quantization:** FP16 and static INT8 PTQ via ONNX Runtime using `deepcrack_calib_150.csv`.

## 4. Metrics & Predictor
- **Standard metrics:** mIoU and Dice.
- **Topological metrics:** Binary-skeleton `clDice` (Shit et al., CVPR 2021), 8-connected components count, and 2D Euler number.
- **Topological targets:** Primary $L_i = \max(0, \text{clDice}_{\text{FP32}} - \text{clDice}_{\text{INT8}})$; secondary $|\Delta \text{clDice}|$.
- **Label-free predictor:**
  - **Primary:** Pixel-averaged Jensen-Shannon Divergence (`JSD`) between FP32 and quantized two-class probabilities.
  - **Sensitivity analysis:** Pixel-averaged KL divergence $D_{\text{KL}}(P_{\text{FP32}} \parallel P_q)$ with $\epsilon = 10^{-8}$.
  - **Control & diagnostics (exploratory):** Divergence over predicted crack pixels ($P > 0.5$), background pixels, foreground pixels, and 3-px boundary band around the FP32 skeleton.
- **Efficiency proxy:** CPU inference latency (fixed thread count) and model file size for FP32, FP16, and INT8.

## 5. Controls & Decision Criteria
- **Positive control (prerequisite):** Synthetic mask perturbation unit tests (`tests/test_metrics.py`: intact, thinned without break, single center gap, multi-fragmented) passed before model training.
- **Power check:** Count test images with $\ge 2$ connected components in ground truth (target $\ge 68$ for $\alpha = 0.05$, power $0.80$, $r = 0.3$); report if underpowered.
- **Decision rule (INT8 on test set):** Predictor is valid if the lower bound of the one-sided 95% bootstrap CI for Spearman correlation with $L_i$ exceeds `0.3`, exceeds the correlation with $|\Delta\text{mIoU}|$, and partial correlation controlling for $\Delta\text{mIoU}$ has a lower CI bound $> 0$.