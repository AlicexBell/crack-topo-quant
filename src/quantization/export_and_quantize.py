import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from PIL import Image
import torch
import yaml

from src.metrics.topology_and_divergence import (
    compute_cldice,
    compute_iou_and_dice,
    compute_jsd,
    compute_kl_divergence,
    compute_topological_descriptors,
)
from src.training.train import build_model


def read_csv_rows(csv_path: Path, limit: int | None = None) -> list[dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[:limit] if limit is not None else rows


def preprocess_image(img_path: str, image_size: tuple[int, int]) -> np.ndarray:
    """Deterministic validation/calibration preprocessing matching DeepCrackDataset."""
    with Image.open(img_path) as im:
        im = im.convert("RGB").resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)


def load_gt_mask(mask_path: str, image_size: tuple[int, int]) -> np.ndarray:
    with Image.open(mask_path) as mk:
        mk = mk.convert("L").resize((image_size[1], image_size[0]), Image.Resampling.NEAREST)
        return (np.asarray(mk, dtype=np.uint8) > 127).astype(np.uint8)


def softmax_fg(logits: np.ndarray) -> np.ndarray:
    """Compute foreground (crack) probability map (H, W) from logits (1, 2, H, W)."""
    shifted = logits[0] - np.max(logits[0], axis=0, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=0, keepdims=True)
    return probs[1].astype(np.float32)


class DeepCrackCalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths: list[str], image_size: tuple[int, int], input_name: str = "input"):
        self.image_paths = image_paths
        self.image_size = image_size
        self.input_name = input_name
        self._iter = iter(self.image_paths)

    def get_next(self):
        path = next(self._iter, None)
        if path is None:
            return None
        return {self.input_name: preprocess_image(path, self.image_size)}

    def rewind(self):
        self._iter = iter(self.image_paths)


def evaluate_onnx_on_val(
    onnx_path: Path,
    val_rows: list[dict[str, str]],
    image_size: tuple[int, int],
    fp32_probs: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    sess = ort.InferenceSession(onnx_path.as_posix(), providers=["CPUExecutionProvider"])
    ious, dices, cldices, comp_diffs, jsds, kls = [], [], [], [], [], []
    quant_probs: dict[str, np.ndarray] = {}

    for row in val_rows:
        img_id = Path(row["image_path"]).stem
        inp = preprocess_image(row["image_path"], image_size)
        gt = load_gt_mask(row["mask_path"], image_size)

        logits = sess.run(["logits"], {"input": inp})[0]
        prob_fg = softmax_fg(logits)
        pred = (prob_fg >= 0.5).astype(np.uint8)

        iou, dice = compute_iou_and_dice(pred, gt)
        cl_dice = compute_cldice(pred, gt)
        pred_topo = compute_topological_descriptors(pred)
        gt_topo = compute_topological_descriptors(gt)

        ref_prob = fp32_probs[img_id]
        jsd_val = compute_jsd(ref_prob, prob_fg)
        kl_val = compute_kl_divergence(ref_prob, prob_fg)

        ious.append(iou)
        dices.append(dice)
        cldices.append(cl_dice)
        comp_diffs.append(abs(pred_topo["num_components"] - gt_topo["num_components"]))
        jsds.append(jsd_val)
        kls.append(kl_val)
        quant_probs[img_id] = prob_fg

    summary = {
        "mean_iou": float(np.mean(ious)),
        "mean_dice": float(np.mean(dices)),
        "mean_cldice": float(np.mean(cldices)),
        "mean_abs_comp_diff": float(np.mean(comp_diffs)),
        "mean_jsd_vs_fp32": float(np.mean(jsds)),
        "mean_kl_vs_fp32": float(np.mean(kls)),
    }
    return summary, quant_probs


def process_model(config_path: Path, seed: int, calib_csv: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    image_size = tuple(cfg["data"]["image_size"])
    ckpt_dir = Path(cfg["output"]["checkpoint_dir"]) / f"seed_{seed}"
    res_dir = Path(cfg["output"]["results_dir"]) / f"seed_{seed}"
    onnx_dir = ckpt_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / "best_fp32.pt"
    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"

    # 1. Load trained FP32 PyTorch model
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    fp32_onnx = onnx_dir / "model_fp32.onnx"
    fp32_prep_onnx = onnx_dir / "model_fp32_prep.onnx"
    fp16_onnx = onnx_dir / "model_fp16.onnx"
    int8_onnx = onnx_dir / "model_int8.onnx"

    # 2. Export to single self-contained ONNX FP32 file (opset 17, dynamo=False)
    dummy = torch.randn(1, 3, image_size[0], image_size[1])
    torch.onnx.export(
        model,
        dummy,
        fp32_onnx.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=False,
        dynamo=False,
    )

    # 3. Numerical verification against PyTorch on 20 fixed validation images
    val_rows = read_csv_rows(Path(cfg["data"]["val_csv"]))
    val_20 = val_rows[:20]

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess_fp32 = ort.InferenceSession(fp32_onnx.as_posix(), sess_options=so, providers=["CPUExecutionProvider"])    
    max_abs_diff = 0.0
    mismatched_pixels = 0
    total_pixels = 0

    with torch.no_grad():
        for row in val_20:
            inp_np = preprocess_image(row["image_path"], image_size)
            pt_logits = model(torch.from_numpy(inp_np)).numpy()
            ort_logits = sess_fp32.run(["logits"], {"input": inp_np})[0]

            diff = float(np.max(np.abs(pt_logits - ort_logits)))
            max_abs_diff = max(max_abs_diff, diff)

            pt_pred = pt_logits.argmax(axis=1)
            ort_pred = ort_logits.argmax(axis=1)
            mismatched_pixels += int(np.sum(pt_pred != ort_pred))
            total_pixels += int(pt_pred.size)

    argmax_agreement = 1.0 - (mismatched_pixels / total_pixels)
    verification = {
        "model": cfg["experiment_name"],
        "seed": seed,
        "num_images": len(val_20),
        "max_abs_logit_diff": max_abs_diff,
        "passes_1e4_tolerance": bool(max_abs_diff <= 1e-4),
        "argmax_agreement_ratio": argmax_agreement,
        "argmax_100_percent_match": bool(mismatched_pixels == 0),
    }
    print(f"[{cfg['experiment_name']} | seed={seed}] Numerical verification: {json.dumps(verification)}")
    assert verification["passes_1e4_tolerance"], f"ONNX FP32 diff too high: {max_abs_diff}"
    assert verification["argmax_100_percent_match"], f"Argmax mismatch on {mismatched_pixels} pixels"

    # 4. FP16 weights (activations and out-of-range BN stats stay FP32; see decisions.md)
    model_fp16_proto = onnx.load(fp32_onnx.as_posix())
    n_cast = 0
    for init in model_fp16_proto.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size > 0 and np.abs(arr).max() <= 65504.0:
                arr16 = arr.astype(np.float16).astype(np.float32)
                init.CopyFrom(numpy_helper.from_array(arr16, init.name))
                n_cast += 1
    onnx.checker.check_model(model_fp16_proto)
    onnx.save(model_fp16_proto, fp16_onnx.as_posix())
    print(f"[{cfg['experiment_name']} | seed={seed}] FP16 weights rounded: {n_cast} tensors")

    # 5. Pre-processing & Static INT8 calibration on 150 disjoint training images
    calib_rows = read_csv_rows(calib_csv)
    calib_paths = [r["image_path"] for r in calib_rows]
    assert len(calib_paths) == 150, f"Expected 150 calibration images, got {len(calib_paths)}"

    quant_pre_process(
        input_model_path=fp32_onnx.as_posix(),
        output_model_path=fp32_prep_onnx.as_posix(),
        skip_symbolic_shape=True,
    )
    calib_reader = DeepCrackCalibrationReader(calib_paths, image_size=image_size, input_name="input")
    quantize_static(
        model_input=fp32_prep_onnx.as_posix(),
        model_output=int8_onnx.as_posix(),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    # 6. Evaluate FP32, FP16, and INT8 on validation set (30 images) and save probabilities
    fp32_probs_npz = np.load(res_dir / "val_probs_fp32.npz")
    fp32_probs = {k: fp32_probs_npz[k] for k in fp32_probs_npz.files}

    val_summary_fp32, _ = evaluate_onnx_on_val(fp32_onnx, val_rows, image_size, fp32_probs)
    val_summary_fp16, val_probs_fp16 = evaluate_onnx_on_val(fp16_onnx, val_rows, image_size, fp32_probs)
    val_summary_int8, val_probs_int8 = evaluate_onnx_on_val(int8_onnx, val_rows, image_size, fp32_probs)

    np.savez_compressed(res_dir / "val_probs_fp16.npz", **val_probs_fp16)
    np.savez_compressed(res_dir / "val_probs_int8.npz", **val_probs_int8)

    sizes_mb = {
        "fp32_mb": round(fp32_onnx.stat().st_size / (1024 * 1024), 2),
        "fp16_mb": round(fp16_onnx.stat().st_size / (1024 * 1024), 2),
        "int8_mb": round(int8_onnx.stat().st_size / (1024 * 1024), 2),
    }

    report = {
        "verification": verification,
        "model_sizes": sizes_mb,
        "validation_metrics": {
            "fp32_onnx": val_summary_fp32,
            "fp16_onnx": val_summary_fp16,
            "int8_onnx": val_summary_int8,
        },
    }
    with open(res_dir / "ptq_val_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[{cfg['experiment_name']} | seed={seed}] Sizes (MB): {sizes_mb}")
    print(f"[{cfg['experiment_name']} | seed={seed}] Val FP32: {json.dumps(val_summary_fp32)}")
    print(f"[{cfg['experiment_name']} | seed={seed}] Val FP16: {json.dumps(val_summary_fp16)}")
    print(f"[{cfg['experiment_name']} | seed={seed}] Val INT8: {json.dumps(val_summary_int8)}\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Export to ONNX, verify numerically, and run FP16/INT8 PTQ.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calib-csv", type=str, default="data/splits/deepcrack_calib_150.csv")
    args = parser.parse_args()

    configs = [Path("configs/unet.yaml"), Path("configs/segformer.yaml")]
    all_verifications = {}

    for cfg_path in configs:
        rep = process_model(cfg_path, seed=args.seed, calib_csv=Path(args.calib_csv))
        all_verifications[cfg_path.stem] = rep["verification"]

    ver_out = Path("results/onnx_verification.json")
    with open(ver_out, "w", encoding="utf-8") as f:
        json.dump(all_verifications, f, indent=2)
    print(f"Saved global verification report to {ver_out}")


if __name__ == "__main__":
    main()