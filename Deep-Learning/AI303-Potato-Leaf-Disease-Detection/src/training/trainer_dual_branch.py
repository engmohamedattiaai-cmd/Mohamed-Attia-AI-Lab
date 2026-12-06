
from pathlib import Path
import csv
import time
import gc

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from src.datasets.potato_dataset import build_dataloaders
from src.models.dual_branch import build_dual_branch


# ==========================================
# 1. Configuration
# ==========================================

DATA_DIR = Path("data/raw/original_dataset")

CHECKPOINT_DIR = Path("outputs/checkpoints")
RESULTS_DIR = Path("outputs/results")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / "dual_branch_best.pth"
HISTORY_PATH = RESULTS_DIR / "dual_branch_history.csv"

BATCH_SIZE = 1
IMAGE_SIZE = 224
EPOCHS = 5

LEARNING_RATE = 0.0001
PATIENCE = 2
ACCUMULATION_STEPS = 4

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ==========================================
# 2. Memory settings
# ==========================================

if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

    try:
        torch.cuda.set_per_process_memory_fraction(0.85)
    except Exception:
        pass

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ==========================================
# 3. Data
# ==========================================

print("\nLoading dataset...")

loaders = build_dataloaders(
    data_dir=DATA_DIR,
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    num_workers=NUM_WORKERS
)

train_loader = loaders["Training"]
val_loader = loaders["Validation"]

print("Training images:", len(train_loader.dataset))
print("Validation images:", len(val_loader.dataset))
print("Device:", DEVICE)
print("Mixed Precision:", USE_AMP)


# ==========================================
# 4. Model
# ==========================================

print("\nLoading Dual Branch model...")

model = build_dual_branch(
    num_classes=3,
    pretrained=True
).to(DEVICE)

# Freeze CNN branch
for param in model.cnn_branch.parameters():
    param.requires_grad = False

# Freeze ViT branch
for param in model.vit_branch.parameters():
    param.requires_grad = False

# Train classifier only
for param in model.classifier.parameters():
    param.requires_grad = True

# Frozen feature extractors stay in evaluation mode
model.cnn_branch.eval()
model.vit_branch.eval()

criterion = nn.CrossEntropyLoss()

optimizer = AdamW(
    model.classifier.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# ==========================================
# 5. Training function
# ==========================================

def train_one_epoch(epoch):

    model.classifier.train()
    model.cnn_branch.eval()
    model.vit_branch.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{EPOCHS} - Training"
    )

    for batch_index, (images, labels) in enumerate(progress):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Extract frozen features without gradients
        with torch.no_grad():

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                cnn_features = model.cnn_branch(images)
                vit_features = model.vit_branch(images)

                combined_features = torch.cat(
                    (cnn_features, vit_features),
                    dim=1
                )

        # Train classifier with mixed precision
        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            outputs = model.classifier(combined_features)

            loss = criterion(outputs, labels)
            scaled_loss = loss / ACCUMULATION_STEPS

        scaler.scale(scaled_loss).backward()

        # Gradient accumulation
        should_update = (
            (batch_index + 1) % ACCUMULATION_STEPS == 0
            or (batch_index + 1) == len(train_loader)
        )

        if should_update:

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            accuracy=f"{100 * correct / max(total, 1):.2f}%"
        )

        del images, labels
        del cnn_features, vit_features
        del combined_features, outputs, loss, scaled_loss

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 6. Validation function
# ==========================================

def validate(epoch):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        progress = tqdm(
            val_loader,
            desc=f"Epoch {epoch}/{EPOCHS} - Validation"
        )

        for images, labels in progress:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                accuracy=f"{100 * correct / max(total, 1):.2f}%"
            )

            del images, labels, outputs, loss

    val_loss = running_loss / total
    val_accuracy = 100 * correct / total

    return val_loss, val_accuracy


# ==========================================
# 7. Training loop
# ==========================================

best_accuracy = 0.0
epochs_without_improvement = 0

history = []

print("\nStarting Dual Branch training...")
print("Only the classifier will be trained.")
print("CNN and ViT feature extractors are frozen.")

start_time = time.time()

try:

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 55)
        print(f"Epoch {epoch}/{EPOCHS}")
        print("=" * 55)

        train_loss, train_accuracy = train_one_epoch(epoch)

        val_loss, val_accuracy = validate(epoch)

        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        # Save history after each epoch
        with open(
            HISTORY_PATH,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "train_accuracy",
                    "val_loss",
                    "val_accuracy"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

        # Save best checkpoint
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_accuracy": best_accuracy
            }, CHECKPOINT_PATH)

            print("\nBest model saved!")

        else:

            epochs_without_improvement += 1

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        gc.collect()

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

except KeyboardInterrupt:

    print("\nTraining interrupted by user.")

finally:

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    gc.collect()

elapsed_time = (time.time() - start_time) / 60

print("\n" + "=" * 55)
print("DUAL BRANCH TRAINING FINISHED")
print("=" * 55)

print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print(f"Training Time: {elapsed_time:.2f} minutes")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"History: {HISTORY_PATH}")
