import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
import yaml

from src.datasets.deepcrack_dataset import DeepCrackDataset
from src.metrics.topology_and_divergence import (
    compute_cldice,
    compute_iou_and_dice,
    compute_topological_descriptors,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SegFormerWrapper(nn.Module):
    def __init__(self, pretrained_name: str = "nvidia/mit-b0", num_classes: int = 2):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(model_cfg: dict) -> nn.Module:
    arch = model_cfg["architecture"].lower()
    if arch == "unet":
        return smp.Unet(
            encoder_name=model_cfg["encoder_name"],
            encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
            in_channels=model_cfg.get("in_channels", 3),
            classes=model_cfg.get("classes", 2),
        )
    if arch == "segformer":
        return SegFormerWrapper(
            pretrained_name=model_cfg.get("pretrained_name", "nvidia/mit-b0"),
            num_classes=model_cfg.get("classes", 2),
        )
    raise ValueError(f"Unsupported architecture: {arch}")


class BCEDiceLoss(nn.Module):
    """Combined CrossEntropy + Soft Dice Loss for imbalanced crack segmentation."""

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = torch.softmax(logits, dim=1)[:, 1]
        targets_f = (targets == 1).float()

        intersection = (probs * targets_f).sum(dim=(1, 2))
        union = probs.sum(dim=(1, 2)) + targets_f.sum(dim=(1, 2))
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (union + self.smooth)).mean()
        return 0.5 * ce_loss + 0.5 * dice_loss


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], list[dict], dict[str, np.ndarray]]:
    model.eval()
    per_image_rows = []
    prob_maps: dict[str, np.ndarray] = {}

    for batch in val_loader:
        images = batch["image"].to(device)
        masks = batch["mask"].numpy()
        image_ids = batch["image_id"]

        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # foreground probability (B, H, W)
        preds = (probs >= 0.5).astype(np.uint8)

        for i, img_id in enumerate(image_ids):
            gt_mask = masks[i].astype(np.uint8)
            pred_mask = preds[i]
            prob_fg = probs[i].astype(np.float32)

            iou, dice = compute_iou_and_dice(pred_mask, gt_mask)
            cl_dice = compute_cldice(pred_mask, gt_mask)
            pred_topo = compute_topological_descriptors(pred_mask)
            gt_topo = compute_topological_descriptors(gt_mask)

            per_image_rows.append(
                {
                    "image_id": img_id,
                    "iou": iou,
                    "dice": dice,
                    "cldice": cl_dice,
                    "pred_components": pred_topo["num_components"],
                    "gt_components": gt_topo["num_components"],
                    "pred_euler": pred_topo["euler_number"],
                    "gt_euler": gt_topo["euler_number"],
                }
            )
            prob_maps[img_id] = prob_fg

    summary = {
        "mean_iou": float(np.mean([r["iou"] for r in per_image_rows])),
        "mean_dice": float(np.mean([r["dice"] for r in per_image_rows])),
        "mean_cldice": float(np.mean([r["cldice"] for r in per_image_rows])),
    }
    return summary, per_image_rows, prob_maps


def main():
    parser = argparse.ArgumentParser(description="Train FP32 segmentation baseline on DeepCrack.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Optional override for training seed (0, 1, 2).")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 epoch on a tiny subset to verify pipeline.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed) if args.seed is not None else int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running experiment '{cfg['experiment_name']}' | seed={seed} | device={device} | dry_run={args.dry_run}")

    img_size = tuple(cfg["data"]["image_size"])
    train_ds = DeepCrackDataset(cfg["data"]["train_csv"], image_size=img_size, is_train=True)
    val_ds = DeepCrackDataset(cfg["data"]["val_csv"], image_size=img_size, is_train=False)

    # Strict leakage check: ensure train and val are completely disjoint and contain zero test images
    train_paths = {p for p, _ in train_ds.samples}
    val_paths = {p for p, _ in val_ds.samples}
    assert train_paths.isdisjoint(val_paths), "Data leakage: train and validation splits overlap!"
    assert not any("test_img" in p for p in train_paths | val_paths), "Data leakage: test images found in train/val!"

    if args.dry_run:
        train_ds.samples = train_ds.samples[:16]
        val_ds.samples = val_ds.samples[:4]

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=0 if args.dry_run else int(cfg["data"].get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(cfg["model"]).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = 1 if args.dry_run else int(cfg["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    base_ckpt = Path("checkpoints/dry_run") if args.dry_run else Path(cfg["output"]["checkpoint_dir"])
    base_res = Path("results/dry_run") if args.dry_run else Path(cfg["output"]["results_dir"])
    ckpt_dir = base_ckpt / f"seed_{seed}"
    res_dir = base_res / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    best_val_dice = -1.0
    best_epoch = -1
    patience = int(cfg["training"].get("early_stopping_patience", 15))
    epochs_no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        val_summary, _, _ = evaluate_validation(model, val_loader, device)
        val_dice = val_summary["mean_dice"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_iou": val_summary["mean_iou"],
                "val_dice": val_dice,
                "val_cldice": val_summary["mean_cldice"],
            }
        )

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"Loss: {train_loss:.4f} | "
            f"Val mIoU: {val_summary['mean_iou']:.4f} | "
            f"Val Dice: {val_dice:.4f} | "
            f"Val clDice: {val_summary['mean_cldice']:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "model_state_dict": model.state_dict(),
                    "val_summary": val_summary,
                    "config": cfg,
                },
                ckpt_dir / "best_fp32.pt",
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    # Final evaluation on best checkpoint and export of FP32 validation probabilities
    best_ckpt = torch.load(ckpt_dir / "best_fp32.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_summary, per_image_rows, prob_maps = evaluate_validation(model, val_loader, device)

    with open(res_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_epoch, "best_val_summary": final_summary, "history": history}, f, indent=2)

    with open(res_dir / "val_metrics_fp32.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    np.savez_compressed(res_dir / "val_probs_fp32.npz", **prob_maps)
    print(f"\nCompleted! Best epoch: {best_epoch} | Summary: {json.dumps(final_summary)}")
    print(f"Saved checkpoint to {ckpt_dir / 'best_fp32.pt'} and FP32 probabilities to {res_dir / 'val_probs_fp32.npz'}")


if __name__ == "__main__":
    main()