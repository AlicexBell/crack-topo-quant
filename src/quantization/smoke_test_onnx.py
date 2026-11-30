import csv
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image
import segmentation_models_pytorch as smp
import torch
from transformers import SegformerForSemanticSegmentation

VAL_CSV = Path("data/splits/deepcrack_val_v1.csv")
CALIB_CSV = Path("data/splits/deepcrack_calib_150.csv")
TMP_DIR = Path("checkpoints/smoke_test")
RESULTS_DIR = Path("results")
TMP_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (384, 384)  # (H, W) divisible by 32 for both U-Net and SegFormer


def load_image_tensor(img_path: str) -> np.ndarray:
    with Image.open(img_path) as im:
        im = im.convert("RGB").resize((IMG_SIZE[1], IMG_SIZE[0]), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        return np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)


def read_image_paths(csv_path: Path, limit: int) -> list[str]:
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row["image_path"] for row in reader][:limit]


class CrackCalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths: list[str], input_name: str):
        self.data = iter([{input_name: load_image_tensor(p)} for p in image_paths])

    def get_next(self):
        return next(self.data, None)


class SegFormerWrapper(torch.nn.Module):
    """Wrap HuggingFace SegFormer so forward() returns full-resolution logits (B, 2, H, W)."""

    def __init__(self):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/mit-b0",
            num_labels=2,
            ignore_mismatched_sizes=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=x).logits
        return torch.nn.functional.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )


def build_models() -> dict[str, torch.nn.Module]:
    unet = smp.Unet(
        encoder_name="timm-mobilenetv3_large_100",
        encoder_weights=None,
        in_channels=3,
        classes=2,
    )
    segformer = SegFormerWrapper()
    return {"unet_mobilenetv3": unet.eval(), "segformer_b0": segformer.eval()}


def verify_and_quantize(name: str, model: torch.nn.Module, val_paths: list[str], calib_paths: list[str]) -> dict:
    fp32_path = TMP_DIR / f"{name}_fp32.onnx"
    fp16_path = TMP_DIR / f"{name}_fp16.onnx"
    int8_path = TMP_DIR / f"{name}_int8.onnx"

    dummy = torch.randn(1, 3, IMG_SIZE[0], IMG_SIZE[1])
    torch.onnx.export(
        model,
        dummy,
        fp32_path.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )

    # 1. Numerical check against PyTorch on 20 validation images
    sess_fp32 = ort.InferenceSession(fp32_path.as_posix(), providers=["CPUExecutionProvider"])
    max_abs_diff = 0.0
    argmax_match = True

    with torch.no_grad():
        for p in val_paths:
            inp_np = load_image_tensor(p)
            pt_logits = model(torch.from_numpy(inp_np)).numpy()
            ort_logits = sess_fp32.run(["logits"], {"input": inp_np})[0]

            diff = float(np.max(np.abs(pt_logits - ort_logits)))
            max_abs_diff = max(max_abs_diff, diff)
            if not np.array_equal(pt_logits.argmax(axis=1), ort_logits.argmax(axis=1)):
                argmax_match = False

    # 2. FP16 conversion
    model_fp32_proto = onnx.load(fp32_path.as_posix())
    model_fp16_proto = float16.convert_float_to_float16(model_fp32_proto, keep_io_types=True)
    onnx.save(model_fp16_proto, fp16_path.as_posix())
    sess_fp16 = ort.InferenceSession(fp16_path.as_posix(), providers=["CPUExecutionProvider"])
    out_fp16 = sess_fp16.run(["logits"], {"input": load_image_tensor(val_paths[0])})[0]

    # 3. INT8 static quantization
    calib_reader = CrackCalibrationReader(calib_paths, input_name="input")
    quantize_static(
        model_input=fp32_path.as_posix(),
        model_output=int8_path.as_posix(),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    sess_int8 = ort.InferenceSession(int8_path.as_posix(), providers=["CPUExecutionProvider"])
    out_int8 = sess_int8.run(["logits"], {"input": load_image_tensor(val_paths[0])})[0]

    return {
        "max_abs_logit_diff": max_abs_diff,
        "passes_1e4_tolerance": bool(max_abs_diff <= 1e-4),
        "argmax_all_pixels_match": bool(argmax_match),
        "fp16_output_shape": list(out_fp16.shape),
        "int8_output_shape": list(out_int8.shape),
        "sizes_mb": {
            "fp32": round(fp32_path.stat().st_size / (1024 * 1024), 2),
            "fp16": round(fp16_path.stat().st_size / (1024 * 1024), 2),
            "int8": round(int8_path.stat().st_size / (1024 * 1024), 2),
        },
    }


def main():
    val_20 = read_image_paths(VAL_CSV, limit=20)
    calib_10 = read_image_paths(CALIB_CSV, limit=10)  # 10 images just for smoke test speed

    report = {}
    for name, model in build_models().items():
        print(f"\nRunning ONNX smoke test for {name}...")
        report[name] = verify_and_quantize(name, model, val_20, calib_10)
        print(json.dumps(report[name], indent=2))

    out_json = RESULTS_DIR / "onnx_smoke_test.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved smoke test report to {out_json}")


if __name__ == "__main__":
    main()