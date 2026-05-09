# ================================================================
# FILE: prepare_data.py
# PURPOSE: Automatically splits downloaded dataset into
#          train / val / test folders (70 / 15 / 15 split)
# 
# HOW TO USE:
#   1. Download dataset from Kaggle
#   2. Set DATASET_PATH below to where you extracted it
#   3. Run: python prepare_data.py
# ================================================================

import os
import shutil
import random
from pathlib import Path

# ── CHANGE THIS PATH to where you extracted the dataset ─────────
DATASET_PATH = r"C:\Users\rajas\Downloads\TB_Chest_Radiography_Database"

# ── Output folder (inside your project) ─────────────────────────
OUTPUT_PATH  = "data"

# ── Split ratios ─────────────────────────────────────────────────
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15

# ── Class folder names (must match dataset folder names) ─────────
CLASSES      = ["Normal", "Tuberculosis"]

# Set random seed for reproducibility
random.seed(42)


def create_output_folders():
    """Create train/val/test folders for each class."""
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            path = os.path.join(OUTPUT_PATH, split, cls)
            os.makedirs(path, exist_ok=True)
    print("[INFO] Output folders created.")


def split_and_copy():
    """Split images and copy to train/val/test folders."""

    total_copied = 0

    for cls in CLASSES:
        # Get all image files for this class
        src_folder = os.path.join(DATASET_PATH, cls)

        if not os.path.exists(src_folder):
            print(f"[ERROR] Folder not found: {src_folder}")
            print(f"[INFO]  Check your DATASET_PATH setting.")
            continue

        # Get all image files
        all_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG']:
            all_files.extend(Path(src_folder).glob(ext))

        all_files = [str(f) for f in all_files]
        random.shuffle(all_files)

        total = len(all_files)
        print(f"\n[INFO] Class '{cls}': {total} images found")

        # Calculate split sizes
        train_end = int(total * TRAIN_RATIO)
        val_end   = train_end + int(total * VAL_RATIO)

        train_files = all_files[:train_end]
        val_files   = all_files[train_end:val_end]
        test_files  = all_files[val_end:]

        print(f"       Train: {len(train_files)} | "
              f"Val: {len(val_files)} | "
              f"Test: {len(test_files)}")

        # Copy files to respective folders
        splits = {
            "train" : train_files,
            "val"   : val_files,
            "test"  : test_files
        }

        for split_name, files in splits.items():
            dest_folder = os.path.join(OUTPUT_PATH, split_name, cls)

            for i, src_file in enumerate(files):
                filename = os.path.basename(src_file)
                dst_file = os.path.join(dest_folder, filename)

                # Avoid filename conflicts
                if os.path.exists(dst_file):
                    name, ext = os.path.splitext(filename)
                    dst_file  = os.path.join(
                        dest_folder, f"{name}_{i}{ext}"
                    )

                shutil.copy2(src_file, dst_file)
                total_copied += 1

    print(f"\n[INFO] Total images copied: {total_copied}")
    print(f"[INFO] Data preparation complete!")
    print(f"\n[INFO] Your data is ready in: {OUTPUT_PATH}/")


def verify_split():
    """Print final count of all splits."""
    print("\n" + "=" * 50)
    print("DATASET SPLIT SUMMARY")
    print("=" * 50)

    grand_total = 0
    for split in ["train", "val", "test"]:
        split_total = 0
        print(f"\n{split.upper()}/")
        for cls in CLASSES:
            path  = os.path.join(OUTPUT_PATH, split, cls)
            count = len([
                f for f in os.listdir(path)
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]) if os.path.exists(path) else 0
            print(f"  {cls:<15}: {count} images")
            split_total  += count
            grand_total  += count
        print(f"  {'TOTAL':<15}: {split_total} images")

    print(f"\nGRAND TOTAL     : {grand_total} images")
    print("=" * 50)


if __name__ == "__main__":
    print("=" * 50)
    print("TB DATASET PREPARATION SCRIPT")
    print("=" * 50)
    print(f"Source : {DATASET_PATH}")
    print(f"Output : {OUTPUT_PATH}")
    print("=" * 50)

    create_output_folders()
    split_and_copy()
    verify_split()

    print("\n[INFO] Next step: Run  python train.py")