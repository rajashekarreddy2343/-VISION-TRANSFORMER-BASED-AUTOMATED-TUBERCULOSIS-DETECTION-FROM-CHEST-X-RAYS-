# ================================================================
# FILE: train.py — FIXED VERSION
# FIXES:
#   1. Target out of bounds error
#   2. Val dataset size mismatch
#   3. Explicit class filtering
# ================================================================

import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ----------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------
DATA_DIR        = "data"
MODEL_SAVE_PATH = os.path.join("model", "fine_tuned_vit.pth")
RESULTS_DIR     = "training_results"

IMG_SIZE        = 224
BATCH_SIZE      = 16
NUM_EPOCHS      = 30
BACKBONE_LR     = 1e-4
HEAD_LR         = 1e-3
WEIGHT_DECAY    = 0.01
LABEL_SMOOTHING = 0.1
PATIENCE        = 7
NUM_CLASSES     = 2

# !! IMPORTANT: Explicitly define only 2 classes
# This prevents ImageFolder from picking up extra folders
VALID_CLASSES   = ["Normal", "Tuberculosis"]

IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]

# ----------------------------------------------------------------
# DEVICE
# ----------------------------------------------------------------
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device("cpu")
    print("[INFO] Using CPU")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("model", exist_ok=True)

# ----------------------------------------------------------------
# TRANSFORMS
# ----------------------------------------------------------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.1
    ),
    transforms.RandomAffine(degrees=0, shear=10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    ),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


# ----------------------------------------------------------------
# VERIFY FOLDER STRUCTURE BEFORE LOADING
# ----------------------------------------------------------------
def verify_folders():
    """
    Checks that each split folder contains ONLY
    Normal and Tuberculosis subfolders with images.
    Warns about any extra folders.
    """
    print("\n" + "=" * 55)
    print("VERIFYING FOLDER STRUCTURE")
    print("=" * 55)

    all_ok = True

    for split in ["train", "val", "test"]:
        split_path = os.path.join(DATA_DIR, split)
        print(f"\n  {split}/")

        if not os.path.exists(split_path):
            print(f"    ❌ Folder not found: {split_path}")
            all_ok = False
            continue

        # List all subfolders
        subfolders = [
            d for d in os.listdir(split_path)
            if os.path.isdir(os.path.join(split_path, d))
        ]

        for subfolder in subfolders:
            sub_path = os.path.join(split_path, subfolder)
            imgs     = [
                f for f in os.listdir(sub_path)
                if f.lower().endswith(('.png','.jpg','.jpeg'))
            ]

            if subfolder in VALID_CLASSES:
                icon = "✅" if len(imgs) > 0 else "❌"
                print(f"    {icon} {subfolder}/ → {len(imgs)} images")
                if len(imgs) == 0:
                    all_ok = False
            else:
                # Extra folder found — this causes the error!
                print(f"    ⚠️  EXTRA FOLDER: {subfolder}/ "
                      f"(will be IGNORED in loading)")

    print()
    return all_ok


# ----------------------------------------------------------------
# SAFE DATASET LOADER
# ----------------------------------------------------------------
class SafeImageFolder(datasets.ImageFolder):
    """
    Custom ImageFolder that ONLY loads images from
    VALID_CLASSES folders, ignoring any extra folders.
    This prevents the 'Target out of bounds' error.
    """

    def find_classes(self, directory):
        """Override to only return our 2 valid classes."""

        # Get all folders in directory
        all_classes = [
            d for d in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, d))
        ]

        # Filter to only valid classes
        classes = sorted([
            c for c in all_classes
            if c in VALID_CLASSES
        ])

        if not classes:
            raise FileNotFoundError(
                f"No valid class folders found in {directory}\n"
                f"Looking for: {VALID_CLASSES}\n"
                f"Found: {all_classes}"
            )

        # Create class-to-index mapping
        class_to_idx = {
            cls_name: i
            for i, cls_name in enumerate(classes)
        }

        print(f"    Classes found: {class_to_idx}")
        return classes, class_to_idx


# ----------------------------------------------------------------
# LOAD DATASETS
# ----------------------------------------------------------------
def load_datasets():
    """Load train, val, test using SafeImageFolder."""

    print("\n" + "=" * 55)
    print("LOADING DATASETS")
    print("=" * 55)

    # ── Train ────────────────────────────────────────────────
    print("\n  Loading train/...")
    train_dataset = SafeImageFolder(
        root      = os.path.join(DATA_DIR, "train"),
        transform = train_transform
    )

    # ── Validation ───────────────────────────────────────────
    print("\n  Loading val/...")
    val_dataset   = SafeImageFolder(
        root      = os.path.join(DATA_DIR, "val"),
        transform = eval_transform
    )

    # ── Test ─────────────────────────────────────────────────
    print("\n  Loading test/...")
    test_dataset  = SafeImageFolder(
        root      = os.path.join(DATA_DIR, "test"),
        transform = eval_transform
    )

    print(f"\n  Train samples : {len(train_dataset)}")
    print(f"  Val samples   : {len(val_dataset)}")
    print(f"  Test samples  : {len(test_dataset)}")
    print(f"  Classes       : {train_dataset.classes}")
    print(f"  Class map     : {train_dataset.class_to_idx}")

    # Safety check — must be exactly 2 classes
    assert len(train_dataset.classes) == 2, (
        f"Expected 2 classes, got {train_dataset.classes}\n"
        f"Run the fix command first!"
    )
    assert len(val_dataset.classes) == 2, (
        f"Val has wrong classes: {val_dataset.classes}\n"
        f"Extra folders in data/val/ — remove them!"
    )

    return train_dataset, val_dataset, test_dataset


# ----------------------------------------------------------------
# CREATE DATALOADERS
# ----------------------------------------------------------------
def create_dataloaders(train_ds, val_ds, test_ds):
    """Create DataLoader objects."""

    train_loader = DataLoader(
        train_ds,
        batch_size  = BATCH_SIZE,
        shuffle     = True,
        num_workers = 0,
        pin_memory  = (DEVICE.type == 'cuda')
    )
    val_loader   = DataLoader(
        val_ds,
        batch_size  = BATCH_SIZE,
        shuffle     = False,
        num_workers = 0
    )
    test_loader  = DataLoader(
        test_ds,
        batch_size  = BATCH_SIZE,
        shuffle     = False,
        num_workers = 0
    )

    return train_loader, val_loader, test_loader


# ----------------------------------------------------------------
# BUILD MODEL
# ----------------------------------------------------------------
def build_model():
    """Load pre-trained ViT-B/16."""

    print("\n" + "=" * 55)
    print("BUILDING MODEL")
    print("=" * 55)

    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained  = True,
        num_classes = NUM_CLASSES
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Architecture : ViT-B/16")
    print(f"  Output       : {NUM_CLASSES} classes")
    print(f"  Parameters   : {total_params:,}")

    return model.to(DEVICE)


# ----------------------------------------------------------------
# EVALUATE FUNCTIONS
# ----------------------------------------------------------------
def evaluate(model, loader):
    """Returns accuracy % on given dataloader."""

    model.eval()
    correct = total = 0

    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(DEVICE)
            labels  = labels.to(DEVICE)

            # Safety: clamp labels to valid range
            labels  = torch.clamp(labels, 0, NUM_CLASSES - 1)

            outputs = model(images)
            _, pred = outputs.max(1)
            correct += pred.eq(labels).sum().item()
            total   += labels.size(0)

    return 100. * correct / total if total > 0 else 0.0


def evaluate_with_loss(model, loader, criterion):
    """Returns (accuracy, loss) on given dataloader."""

    model.eval()
    correct      = total = 0
    running_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images  = images.to(DEVICE)
            labels  = labels.to(DEVICE)

            # Safety: clamp labels to valid range [0, NUM_CLASSES-1]
            labels  = torch.clamp(labels, 0, NUM_CLASSES - 1)

            outputs      = model(images)
            loss         = criterion(outputs, labels)
            running_loss += loss.item()

            _, pred  = outputs.max(1)
            correct += pred.eq(labels).sum().item()
            total   += labels.size(0)

    acc  = 100. * correct / total if total > 0 else 0.0
    loss = running_loss / len(loader) if len(loader) > 0 else 0.0
    return acc, loss


# ----------------------------------------------------------------
# STAGE 1: HEAD ONLY TRAINING
# ----------------------------------------------------------------
def stage1_train(model, train_loader, val_loader):
    """Train only the classification head for 5 epochs."""

    print("\n" + "=" * 55)
    print("STAGE 1: Training Head Only (5 epochs)")
    print("=" * 55)

    # Freeze backbone
    for name, param in model.named_parameters():
        param.requires_grad = 'head' in name

    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    print(f"  Trainable parameters: {trainable:,}")

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = HEAD_LR,
        weight_decay = WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    history      = {"val_acc": [], "train_loss": []}
    best_val_acc = 0.0

    for epoch in range(1, 6):
        model.train()
        running_loss = correct = total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            labels = torch.clamp(labels, 0, NUM_CLASSES - 1)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, pred       = outputs.max(1)
            correct      += pred.eq(labels).sum().item()
            total        += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc  = 100. * correct / total
        val_acc    = evaluate(model, val_loader)

        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        print(f"  Epoch {epoch}/5 | "
              f"Loss: {train_loss:.4f} | "
              f"TrainAcc: {train_acc:.2f}% | "
              f"ValAcc: {val_acc:.2f}%")

    print(f"\n  Best Val Acc: {best_val_acc:.2f}%")

    # Unfreeze all parameters
    for param in model.parameters():
        param.requires_grad = True

    return model, history


# ----------------------------------------------------------------
# STAGE 2: FULL FINE-TUNING
# ----------------------------------------------------------------
def stage2_train(model, train_loader, val_loader):
    """Full fine-tuning with differential learning rates."""

    print("\n" + "=" * 55)
    print("STAGE 2: Full Fine-Tuning (up to 25 epochs)")
    print("=" * 55)

    # Differential learning rates
    backbone_params = [
        p for n, p in model.named_parameters()
        if 'head' not in n
    ]
    head_params = [
        p for n, p in model.named_parameters()
        if 'head' in n
    ]

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': BACKBONE_LR},
        {'params': head_params,     'lr': HEAD_LR}
    ], weight_decay=WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=25, eta_min=1e-6
    )

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    best_val_acc   = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    patience_count = 0

    history = {
        "train_loss" : [],
        "train_acc"  : [],
        "val_acc"    : [],
        "val_loss"   : []
    }

    print(f"  Backbone LR : {BACKBONE_LR}")
    print(f"  Head LR     : {HEAD_LR}")
    print(f"  Patience    : {PATIENCE}")
    print()

    start_time = time.time()

    for epoch in range(1, 26):
        epoch_start  = time.time()
        model.train()
        running_loss = correct = total = 0

        # Training loop
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            labels = torch.clamp(labels, 0, NUM_CLASSES - 1)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()

            running_loss += loss.item()
            _, pred       = outputs.max(1)
            correct      += pred.eq(labels).sum().item()
            total        += labels.size(0)

            if (batch_idx + 1) % 20 == 0:
                print(
                    f"  Epoch {epoch:02d}/25 | "
                    f"Batch {batch_idx+1}/{len(train_loader)} | "
                    f"Loss: {running_loss/(batch_idx+1):.4f}",
                    end='\r'
                )

        scheduler.step()

        train_loss = running_loss / len(train_loader)
        train_acc  = 100. * correct / total
        val_acc, val_loss = evaluate_with_loss(
            model, val_loader, criterion
        )
        epoch_time = time.time() - epoch_start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_loss"].append(val_loss)

        print(
            f"\n  Epoch {epoch:02d}/25 | "
            f"Loss: {train_loss:.4f} | "
            f"TrainAcc: {train_acc:.2f}% | "
            f"ValAcc: {val_acc:.2f}% | "
            f"Time: {epoch_time:.0f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_count = 0
            torch.save(best_model_wts, MODEL_SAVE_PATH)
            print(f"  ✅ Best model saved! "
                  f"ValAcc: {val_acc:.2f}%")
        else:
            patience_count += 1
            remaining = PATIENCE - patience_count
            print(f"  ⏳ No improvement. "
                  f"Patience: {patience_count}/{PATIENCE} "
                  f"({remaining} left)")

        # Early stopping
        if patience_count >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}.")
            break

    total_time = time.time() - start_time
    print(f"\n  Training complete in {total_time/60:.1f} minutes")
    print(f"  Best Val Accuracy: {best_val_acc:.2f}%")

    model.load_state_dict(best_model_wts)
    return model, history


# ----------------------------------------------------------------
# FINAL TEST EVALUATION
# ----------------------------------------------------------------
def final_test_evaluation(model, test_loader):
    """Full evaluation on held-out test set."""

    print("\n" + "=" * 55)
    print("FINAL TEST SET EVALUATION")
    print("=" * 55)

    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for images, labels in test_loader:
            images  = images.to(DEVICE)
            labels  = torch.clamp(labels, 0, NUM_CLASSES - 1)
            outputs = model(images)
            probs   = torch.softmax(outputs, dim=1)
            _, pred = outputs.max(1)

            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # Metrics
    cm = confusion_matrix(all_labels, all_preds)

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        total   = tp + tn + fp + fn
        acc     = 100. * (tp + tn) / total if total > 0 else 0
        sens    = 100. * tp / (tp + fn)    if (tp+fn) > 0 else 0
        spec    = 100. * tn / (tn + fp)    if (tn+fp) > 0 else 0
        prec    = 100. * tp / (tp + fp)    if (tp+fp) > 0 else 0
        f1      = (2 * prec * sens / (prec + sens)
                   if (prec + sens) > 0 else 0)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except Exception:
            auc = 0.0

        print(f"\n  Accuracy    : {acc:.2f}%")
        print(f"  Sensitivity : {sens:.2f}%")
        print(f"  Specificity : {spec:.2f}%")
        print(f"  Precision   : {prec:.2f}%")
        print(f"  F1-Score    : {f1:.2f}%")
        print(f"  AUC-ROC     : {auc:.4f}")
        print(f"\n  Confusion Matrix:")
        print(f"  TP={tp} FP={fp}")
        print(f"  FN={fn} TN={tn}")

    print("\n  Classification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=VALID_CLASSES
    ))

    return {"accuracy": acc, "auc": auc}


# ----------------------------------------------------------------
# SAVE TRAINING PLOTS
# ----------------------------------------------------------------
def save_plots(s1_hist, s2_hist):
    """Save training curve plots."""

    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Combined val accuracy
        all_val  = s1_hist["val_acc"] + s2_hist["val_acc"]
        epochs   = range(1, len(all_val) + 1)

        axes[0].plot(epochs, all_val, 'b-o',
                     label='Val Accuracy', linewidth=2)
        if s2_hist["train_acc"]:
            s2_ep = range(
                len(s1_hist["val_acc"]) + 1,
                len(all_val) + 1
            )
            axes[0].plot(s2_ep, s2_hist["train_acc"],
                        'g-s', label='Train Accuracy',
                        linewidth=2)
        axes[0].axvline(x=5, color='red', linestyle='--',
                        label='Stage1→Stage2')
        axes[0].set_title('Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy (%)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Combined loss
        all_loss = s1_hist["train_loss"] + s2_hist["train_loss"]
        axes[1].plot(range(1, len(all_loss)+1), all_loss,
                     'r-o', label='Train Loss', linewidth=2)
        axes[1].axvline(x=5, color='red', linestyle='--')
        axes[1].set_title('Training Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(RESULTS_DIR, "training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n  Plot saved: {path}")

    except Exception as e:
        print(f"  [INFO] Plot saving skipped: {e}")


# ----------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------
def main():
    print("\n" + "=" * 55)
    print("TB DETECTION — ViT-B/16 TRAINING")
    print("=" * 55)
    print(f"Device     : {DEVICE}")
    print(f"Batch size : {BATCH_SIZE}")
    print(f"Save path  : {MODEL_SAVE_PATH}")
    print("=" * 55)

    # Verify folder structure first
    verify_folders()

    # Load datasets (safely)
    train_ds, val_ds, test_ds = load_datasets()

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds
    )

    # Build model
    model = build_model()

    # Stage 1
    model, s1_hist = stage1_train(model, train_loader, val_loader)

    # Stage 2
    model, s2_hist = stage2_train(model, train_loader, val_loader)

    # Test evaluation
    results = final_test_evaluation(model, test_loader)

    # Save plots
    save_plots(s1_hist, s2_hist)

    # Final summary
    print("\n" + "=" * 55)
    print("TRAINING COMPLETE")
    print("=" * 55)
    print(f"  Model saved : {MODEL_SAVE_PATH}")
    print(f"  Test Acc    : {results.get('accuracy',0):.2f}%")
    print(f"  AUC-ROC     : {results.get('auc',0):.4f}")
    print("=" * 55)
    print("\n  Run: python app.py")


if __name__ == "__main__":
    main()