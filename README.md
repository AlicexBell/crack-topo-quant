# Does Post-Training Quantization Break Thin Structures?

A preregistered study on crack segmentation. We measure how post-training quantization (PTQ) to FP16 and INT8 changes the **topology** of crack segmentations on the DeepCrack dataset, beyond what mIoU and Dice report, and test whether a label-free quantity, the Jensen–Shannon divergence between full-precision and quantized predictions, predicts the per-image loss of connectivity.

> **Status: work in progress.** The pipeline, the splits and the full-precision baselines are complete. The test-set analysis has not been run yet, so no conclusions are reported here.

## Motivation

Segmentation models for infrastructure inspection are often compressed for low-power hardware. Overlap metrics such as mIoU and Dice can stay almost unchanged while thin, branching cracks lose connectivity, because a single missing bridge between two fragments costs very few pixels. This project asks:

1. Does PTQ reduce the connectivity of crack segmentations beyond what mIoU and Dice indicate?
2. Can a quantity that needs no annotations, the divergence between FP32 and quantized outputs, predict this loss for individual images? This matters because ground truth is not available in deployment.

The contribution is an experimental characterization plus a test of the predictor. No new topological metric or quantization method is proposed.

## Design

| Item | Choice |
|---|---|
| Dataset | DeepCrack (300 training pairs, 237 test pairs) |
| Architectures | U-Net with MobileNetV3-Large encoder, SegFormer-B0 (`nvidia/mit-b0`) |
| Precisions | FP32 (reference), FP16 (weight-only rounding), INT8 (static QDQ, ONNX Runtime) |
| Topology metrics | clDice on binary skeletons, 8-connected component count, 2D Euler number |
| Primary target | $L_i = \max(0,\ \text{clDice}_{\text{FP32},i} - \text{clDice}_{\text{INT8},i})$ (only degradation is counted) |
| Primary predictor | Pixel-averaged Jensen–Shannon divergence between FP32 and quantized softmax outputs |
| Sensitivity analysis | Pixel-averaged KL divergence with ε = 10⁻⁸ |
| Decision rule | One-sided 95% bootstrap lower bound of the Spearman correlation with $L_i$ above 0.3, higher than the correlation with $\lvert\Delta\text{mIoU}\rvert$, and partial correlation controlling for $\Delta\text{mIoU}$ with a lower bound above 0 |

The predictor test is preregistered. The hypotheses, splits, metrics and decision rules are fixed in [`docs/preregistration.md`](docs/preregistration.md), and every later change is recorded with its date and rationale in [`docs/decisions.md`](docs/decisions.md).

## Data splits

The splits are frozen in `data/splits/`:

- `deepcrack_train_v1.csv`: 270 training images (the official training folder minus the validation set).
- `deepcrack_val_v1.csv`: 30 validation images, selected with seed 42. Used for checkpoint selection and pipeline controls.
- `deepcrack_calib_150.csv`: 150 training images, selected with seed 0, used without labels for INT8 calibration.
- `deepcrack_test.csv`: 237 official test images. Used once, for the final analysis.

The four subsets are checked for disjointness before training. Near-duplicate detection (64-bit dHash, Hamming threshold 4) found no duplicates.

The dataset is not included in this repository (`data/raw/` is ignored by git). Download it from [Kaggle](https://www.kaggle.com/datasets/rukiyeaydn/deepcrack-dataset) under CC BY 4.0 and place it so that the paths in the CSV files resolve, for example `data/raw/DeepCrack/test_img/` and `data/raw/DeepCrack/test_lab/`.

## Repository layout

```
configs/
├── unet.yaml            U-Net training configuration (seed 0, 60 epochs, AdamW, lr 5e-4)
├── segformer.yaml       SegFormer-B0 training configuration (lr 1e-4)
└── quantization.yaml    Quantization settings (currently empty)
data/splits/             Frozen train / validation / calibration / test lists
docs/
├── preregistration.md   Hypotheses, metrics and decision rules (v0.5)
└── decisions.md         Dated log of every decision, with its timing relative to results
src/
├── datasets/            Pair verification, dHash near-duplicate check, dataset loader
├── models/              Model definitions
├── training/            train.py: FP32 training with seed control and validation checkpoints
├── metrics/             mIoU, Dice, clDice, component count, Euler number, JSD and KL
├── quantization/        ONNX export, FP16 and INT8 conversion, smoke test
└── evaluation/          Evaluation code (in progress)
tests/
└── test_metrics.py      Synthetic-mask tests of the topology metrics and divergence functions
```

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` is currently empty and needs to be filled in before this line works. The main packages used by the code are `torch`, `segmentation-models-pytorch`, `timm`, `onnx`, `onnxruntime`, `numpy`, `Pillow`, `PyYAML` and `pytest`. Training was run on a single NVIDIA GeForce RTX 3060 with PyTorch 2.6.0 (CUDA 12.4).

## Usage

Run the metric tests first:

```bash
pytest tests/
```

Train the FP32 baseline (add `--seed` to override the seed in the config, or `--dry-run` for a one-epoch pipeline check):

```bash
python src/training/train.py --config configs/unet.yaml
python src/training/train.py --config configs/segformer.yaml
```

Export to ONNX and run the quantization smoke test:

```bash
python src/quantization/smoke_test_onnx.py
```

## Verification and baselines

Before the test set was evaluated, the following checks were run. They test the implementation, not the hypotheses.

- **Dataset audit.** All 300 training and 237 test pairs are valid, with no missing masks, corrupt files or empty masks. Masks are binarized from {0, 255} to {0, 1}.
- **ONNX export.** Both architectures were checked against PyTorch on 20 validation images. The maximum absolute logit difference was below 10⁻⁴ and argmax agreement was 100%.
- **Metric tests.** The topology metrics were tested on synthetic masks with known topology.
- **Full-precision baselines (validation set, seed 0, single run).** U-Net: mIoU 0.728, Dice 0.838, clDice 0.904. SegFormer-B0: mIoU 0.671, Dice 0.794, clDice 0.875. These are descriptive only: one seed, 30 images, and the same images were used for checkpoint selection.

## Known limitations

- One crack dataset and one training seed so far.
- The FP16 condition rounds weights only. It does not reproduce a full half-precision pipeline and does not reduce file size, because the weights are stored as float32.
- The divergence needs the full-precision reference model, so "label-free" means without annotations, not without a reference model.
- The topological measures are 2D approximations on binary skeletons, not persistent homology.
- The validation set is carved from the training split and was used for checkpoint selection, so it is not independent of the models.
- The two architectures differ in encoder pretraining, decoder initialization, output resolution and learning rate, so the architecture comparison is a comparison of two configurations.
- The square resize (544 × 384 to 384 × 384) changes the aspect ratio of the cracks.

## Status of the analysis

Still to do, in the order fixed by the preregistration: positive control on validation, power check, per-precision correlations with confidence intervals, paired INT8–FP16 comparison, architecture regression, and the outcome report. Results and conclusions will be added here once the test-set analysis is complete.

## Author

Alice Bellenzier.