# ================================================================
# FILE: fix_data.py  — FULLY FIXED VERSION
# FIXES:
#   1. Searches subfolders recursively for images
#   2. Copies FIRST to temp folder, THEN redistributes
#   3. Never deletes source before copy is done
# ================================================================

import os
import shutil
import random
from pathlib import Path

DATA_ROOT   = "data"
TEMP_DIR    = "data_temp"           # Temporary holding folder
CLASSES     = ["Normal", "Tuberculosis"]
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
random.seed(42)

VALID_EXTS  = {
    '.png', '.jpg', '.jpeg',
    '.PNG', '.JPG', '.JPEG',
    '.bmp', '.BMP',
    '.tif', '.tiff',
    '.TIF', '.TIFF',
    '.pgm', '.ppm',
    '.webp'
}


# ----------------------------------------------------------------
# STEP 1: Scan folder structure to understand what we have
# ----------------------------------------------------------------
def scan_and_show():
    """Shows complete folder structure with image counts."""

    print("\n" + "=" * 60)
    print("  SCANNING CURRENT DATA FOLDER STRUCTURE")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        split_path = os.path.join(DATA_ROOT, split)
        if not os.path.exists(split_path):
            print(f"\n  {split}/ — NOT FOUND")
            continue

        print(f"\n  {split}/")

        for cls in CLASSES:
            cls_path = os.path.join(split_path, cls)
            if not os.path.exists(cls_path):
                print(f"    {cls}/ — NOT FOUND")
                continue

            # Count images including subfolders
            all_imgs = find_images_recursive(cls_path)
            print(f"    {cls}/ — {len(all_imgs)} images")

            # Show subfolders if any
            for item in os.listdir(cls_path):
                item_path = os.path.join(cls_path, item)
                if os.path.isdir(item_path):
                    sub_imgs = find_images_recursive(item_path)
                    print(f"      └── {item}/ — {len(sub_imgs)} images")


# ----------------------------------------------------------------
# STEP 2: Find images recursively in any subfolder
# ----------------------------------------------------------------
def find_images_recursive(folder_path):
    """
    Recursively finds ALL image files inside folder_path
    including any subfolders at any depth.
    Returns list of absolute file paths.
    """
    if not os.path.exists(folder_path):
        return []

    image_paths = []

    # os.walk goes into ALL subfolders recursively
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            ext = Path(filename).suffix
            if ext in VALID_EXTS:
                full_path = os.path.join(dirpath, filename)
                image_paths.append(full_path)

    return image_paths


# ----------------------------------------------------------------
# STEP 3: Collect ALL images for each class into TEMP folder
# ----------------------------------------------------------------
def collect_to_temp():
    """
    Gathers ALL images from ALL splits into a temporary folder.
    This is safe — original files are NOT deleted yet.
    """
    print("\n" + "=" * 60)
    print("  STEP 1: COLLECTING ALL IMAGES TO TEMP FOLDER")
    print("=" * 60)

    # Create temp folder
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)

    results = {}

    for cls in CLASSES:
        cls_temp = os.path.join(TEMP_DIR, cls)
        os.makedirs(cls_temp, exist_ok=True)

        print(f"\n  Collecting: {cls}")

        all_found   = []
        split_counts = {}

        # Search in all split folders
        for split in ["train", "val", "test"]:
            folder = os.path.join(DATA_ROOT, split, cls)
            imgs   = find_images_recursive(folder)
            split_counts[split] = len(imgs)
            all_found.extend(imgs)
            print(f"    {split:5s}/ → {len(imgs):5d} images found")

        print(f"    {'─'*35}")
        print(f"    TOTAL → {len(all_found):5d} images")

        if len(all_found) == 0:
            print(f"    ❌ NO IMAGES FOUND FOR {cls}!")
            results[cls] = []
            continue

        # Copy all to temp (with unique names to avoid conflicts)
        print(f"    Copying to temp folder...")
        copied = 0
        for i, src in enumerate(all_found):
            ext      = Path(src).suffix.lower()
            new_name = f"{cls}_{i:05d}{ext}"
            dst      = os.path.join(cls_temp, new_name)
            try:
                shutil.copy2(src, dst)
                copied += 1
            except Exception as e:
                print(f"    [WARN] Could not copy {src}: {e}")

        print(f"    ✅ {copied} images copied to temp/{cls}/")
        results[cls] = find_images_recursive(cls_temp)

    return results


# ----------------------------------------------------------------
# STEP 4: Clear all existing data folders
# ----------------------------------------------------------------
def clear_all_data_folders():
    """Removes all images from train/val/test folders."""

    print("\n" + "=" * 60)
    print("  STEP 2: CLEARING OLD DATA FOLDERS")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            folder = os.path.join(DATA_ROOT, split, cls)
            if os.path.exists(folder):
                # Remove entire folder and recreate empty
                shutil.rmtree(folder)
                os.makedirs(folder, exist_ok=True)
                print(f"  ✅ Cleared: {split}/{cls}/")
            else:
                os.makedirs(folder, exist_ok=True)
                print(f"  ✅ Created: {split}/{cls}/")


# ----------------------------------------------------------------
# STEP 5: Split and distribute from temp to final folders
# ----------------------------------------------------------------
def split_from_temp(collected):
    """
    Takes images from temp folder and distributes them
    into train/val/test with correct ratios.
    """

    print("\n" + "=" * 60)
    print("  STEP 3: SPLITTING AND COPYING TO FINAL FOLDERS")
    print("=" * 60)

    for cls in CLASSES:
        images = collected.get(cls, [])

        if len(images) == 0:
            print(f"\n  ❌ Skipping {cls} — no images collected")
            continue

        print(f"\n  Class: {cls} ({len(images)} total images)")

        # Shuffle
        random.shuffle(images)
        total = len(images)

        # Calculate sizes
        train_end  = int(total * TRAIN_RATIO)
        val_end    = train_end + int(total * VAL_RATIO)

        splits_data = {
            "train" : images[:train_end],
            "val"   : images[train_end:val_end],
            "test"  : images[val_end:]
        }

        print(f"  Split: train={len(splits_data['train'])} | "
              f"val={len(splits_data['val'])} | "
              f"test={len(splits_data['test'])}")

        # Copy to final destinations
        for split_name, file_list in splits_data.items():
            dest = os.path.join(DATA_ROOT, split_name, cls)
            os.makedirs(dest, exist_ok=True)

            for i, src in enumerate(file_list):
                ext      = Path(src).suffix.lower()
                new_name = f"{cls}_{i:05d}{ext}"
                dst      = os.path.join(dest, new_name)
                try:
                    shutil.copy2(src, dst)
                except Exception as e:
                    print(f"  [WARN] {e}")

            final_count = len(find_images_recursive(dest))
            print(f"    ✅ {split_name:5s}/{cls:<20}: {final_count:5d} images")


# ----------------------------------------------------------------
# STEP 6: Cleanup temp folder
# ----------------------------------------------------------------
def cleanup_temp():
    """Removes the temporary folder."""
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
        print(f"\n  ✅ Temp folder removed.")


# ----------------------------------------------------------------
# STEP 7: Final verification
# ----------------------------------------------------------------
def verify():
    """Shows final image counts and readiness check."""

    print("\n" + "=" * 60)
    print("  FINAL VERIFICATION")
    print("=" * 60)

    grand_total = 0
    all_ok      = True
    check_pairs = []

    for split in ["train", "val", "test"]:
        split_total = 0
        print(f"\n  {split.upper()}/")

        for cls in CLASSES:
            path  = os.path.join(DATA_ROOT, split, cls)
            imgs  = find_images_recursive(path)
            count = len(imgs)

            icon         = "✅" if count > 0 else "❌"
            split_total  += count
            grand_total  += count

            if count == 0:
                all_ok = False

            print(f"    {icon} {cls:<20}: {count:>5} images")

            if split in ["train", "val"]:
                check_pairs.append((split, cls, count))

        print(f"       {'─'*32}")
        print(f"       {'Subtotal':<20}: {split_total:>5} images")

    print(f"\n  {'─'*42}")
    print(f"  GRAND TOTAL                    : {grand_total:>5} images")
    print("=" * 60)

    # Readiness check
    print("\n  READINESS CHECK FOR train.py:")
    checks_ok = 0
    for split, cls, count in check_pairs:
        icon = "✅" if count > 0 else "❌"
        print(f"    {icon} {split}/{cls}: {count} images")
        if count > 0:
            checks_ok += 1

    if checks_ok == len(check_pairs):
        print("\n  🎉 ALL CHECKS PASSED!")
        print("\n  ▶ Run next:  python train.py")
    else:
        print("\n  ❌ Some folders are empty!")
        print("     Check the scan output above.")

    return all_ok


# ----------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------
def main():
    print("\n" + "=" * 60)
    print("  TB DATA FIX SCRIPT — SAFE VERSION")
    print("  Copies first, then redistributes")
    print("=" * 60)

    # Show current structure
    scan_and_show()

    print("\n  Starting redistribution...")
    print("  (This copies files safely without data loss)\n")

    # Step 1: Collect everything to temp
    collected = collect_to_temp()

    # Check if we got anything
    total_found = sum(len(v) for v in collected.values())
    if total_found == 0:
        print("\n❌ NO IMAGES FOUND ANYWHERE!")
        print("\nPossible reasons:")
        print("  1. Images are in a different location")
        print("  2. Image files have unsupported extensions")
        print("  3. Files are not in data/val/Normal or")
        print("     data/val/Tuberculosis folders")
        print("\nManual check — run this:")
        print('  python -c "')
        print('  import os')
        print('  for r,d,f in os.walk(\'data\'):')
        print('      imgs=[x for x in f if x.endswith(')
        print('          (\'.png\',\'.jpg\',\'.jpeg\'))]')
        print('      if imgs:')
        print('          print(r, len(imgs))')
        print('  "')
        return

    # Step 2: Clear old folders
    clear_all_data_folders()

    # Step 3: Split and copy to final destinations
    split_from_temp(collected)

    # Step 4: Remove temp folder
    cleanup_temp()

    # Step 5: Verify
    verify()


if __name__ == "__main__":
    main()