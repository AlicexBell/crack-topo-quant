import csv
from pathlib import Path
import numpy as np
from PIL import Image

RAW_DIR = Path("data/raw/DeepCrack")
SPLITS_DIR = Path("data/splits")
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def get_image_pairs(img_dir: Path, mask_dir: Path):
    imgs = sorted([p for p in img_dir.iterdir() if p.is_file()])
    masks = sorted([p for p in mask_dir.iterdir() if p.is_file()])
    mask_map = {m.stem: m for m in masks}

    pairs = []
    missing_masks = []
    for img_path in imgs:
        if img_path.stem in mask_map:
            pairs.append((img_path, mask_map[img_path.stem]))
        else:
            missing_masks.append(img_path.name)
    return pairs, missing_masks


def compute_dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit difference hash to detect near-duplicate images."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff.flatten()


def inspect_split(pairs, split_name: str):
    sizes = set()
    modes = set()
    mask_unique_vals = set()
    corrupted = []
    hashes = []
    fg_ratios = []

    for img_path, mask_path in pairs:
        try:
            with Image.open(img_path) as im, Image.open(mask_path) as mk:
                im.load()
                mk.load()
                sizes.add((im.size, mk.size))
                modes.add((im.mode, mk.mode))

                if im.size != mk.size:
                    corrupted.append((img_path.name, f"Size mismatch: {im.size} vs {mk.size}"))

                mk_arr = np.asarray(mk.convert("L"))
                vals = np.unique(mk_arr)
                mask_unique_vals.update(vals.tolist())

                fg_ratio = float((mk_arr > 127).mean())
                fg_ratios.append(fg_ratio)

                hashes.append((img_path.name, compute_dhash(im)))
        except Exception as e:
            corrupted.append((img_path.name, str(e)))

    print(f"\n=== {split_name.upper()} SPLIT REPORT ===")
    print(f"Valid pairs: {len(pairs)} | Errors/Corrupted: {len(corrupted)}")
    if corrupted:
        print("Error details (first 5):", corrupted[:5])
    print(f"Resolutions (img, mask): {sizes}")
    print(f"Color modes (img, mask): {modes}")
    print(
        f"Mask pixel values (min/max/unique count): "
        f"{min(mask_unique_vals)} / {max(mask_unique_vals)} ({len(mask_unique_vals)} unique values)"
    )
    print(f"Mean crack pixel ratio: {np.mean(fg_ratios) * 100:.2f}% | Empty masks: {sum(r == 0 for r in fg_ratios)}")
    return hashes


def find_near_duplicates(hashes_a, hashes_b=None, max_hamming_dist: int = 4):
    """Find image pairs with 64-bit Hamming distance <= max_hamming_dist."""
    duplicates = []
    same_set = hashes_b is None
    target = hashes_a if same_set else hashes_b

    for i, (name_a, h_a) in enumerate(hashes_a):
        start_j = i + 1 if same_set else 0
        for j in range(start_j, len(target)):
            name_b, h_b = target[j]
            dist = int(np.count_nonzero(h_a != h_b))
            if dist <= max_hamming_dist:
                duplicates.append((name_a, name_b, dist))
    return duplicates


def main():
    # Adjust folder names if the extracted archive uses different subfolder names
    train_pairs, miss_tr = get_image_pairs(RAW_DIR / "train_img", RAW_DIR / "train_lab")
    test_pairs, miss_te = get_image_pairs(RAW_DIR / "test_img", RAW_DIR / "test_lab")

    print(f"Missing masks -> Train: {len(miss_tr)}, Test: {len(miss_te)}")
    train_hashes = inspect_split(train_pairs, "train")
    test_hashes = inspect_split(test_pairs, "test")

    dup_train = find_near_duplicates(train_hashes, max_hamming_dist=4)
    dup_cross = find_near_duplicates(train_hashes, test_hashes, max_hamming_dist=4)

    print("\n=== NEAR-DUPLICATE CHECK (Hamming <= 4) ===")
    print(f"Within-train near-duplicates: {len(dup_train)} -> {dup_train[:10]}")
    print(f"Train-vs-test overlap: {len(dup_cross)} -> {dup_cross[:10]}")

    # Generate frozen splits (seed=42 for val=30, seed=0 for calib=150)
    rng_val = np.random.default_rng(42)
    indices = np.arange(len(train_pairs))
    rng_val.shuffle(indices)

    val_idx = sorted(indices[:30].tolist())
    tr_idx = sorted(indices[30:].tolist())

    rng_cal = np.random.default_rng(0)
    cal_idx = sorted(rng_cal.choice(tr_idx, size=150, replace=False).tolist())

    def save_csv(filename: str, pair_list):
        out_path = SPLITS_DIR / filename
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "mask_path"])
            for img_p, mask_p in pair_list:
                writer.writerow([img_p.as_posix(), mask_p.as_posix()])
        print(f"Saved {out_path} ({len(pair_list)} rows)")

    save_csv("deepcrack_train_v1.csv", [train_pairs[i] for i in tr_idx])
    save_csv("deepcrack_val_v1.csv", [train_pairs[i] for i in val_idx])
    save_csv("deepcrack_calib_150.csv", [train_pairs[i] for i in cal_idx])
    save_csv("deepcrack_test.csv", test_pairs)


if __name__ == "__main__":
    main()