
from pathlib import Path
import copy
import time

import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import accuracy_score

from src.datasets.potato_dataset import build_dataloaders
from src.models.mobilenetv2 import build_mobilenetv2


# ==========================================
# CONFIGURATION
# ==========================================
MODEL_NAME = "mobilenetv2"

BATCH_SIZE = 4
IMAGE_SIZE = 160
EPOCHS = 15
LEARNING_RATE = 0.0001
PATIENCE = 4

NUM_CLASSES = 3
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_DIR = Path("outputs/checkpoints")
RESULTS_DIR = Path("outputs/results")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / "mobilenetv2_best.pth"
HISTORY_PATH = RESULTS_DIR / "mobilenetv2_history.csv"


# ==========================================
# GPU SETTINGS
# ==========================================
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.65, 0)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()


# ==========================================
# TRAINING FUNCTION
# ==========================================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_accuracy = accuracy_score(all_labels, all_predictions)

    return epoch_loss, epoch_accuracy


# ==========================================
# VALIDATION FUNCTION
# ==========================================
def validate(model, loader, criterion):
    model.eval()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    val_loss = running_loss / len(loader.dataset)
    val_accuracy = accuracy_score(all_labels, all_predictions)

    return val_loss, val_accuracy


# ==========================================
# MAIN
# ==========================================
def main():

    print("=" * 55)
    print("MOBILENETV2 TRAINING")
    print("=" * 55)

    print(f"Device: {DEVICE}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\nLoading dataset...")

    loaders = build_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=NUM_WORKERS,
    )

    train_loader = loaders["Training"]
    val_loader = loaders["Validation"]

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")

    print("\nBuilding MobileNetV2 model...")

    model = build_mobilenetv2(
        num_classes=NUM_CLASSES,
        pretrained=True,
    )

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_val_accuracy = 0.0
    best_model_weights = None
    patience_counter = 0

    history = []

    print("\nStarting training...\n")

    start_time = time.time()

    for epoch in range(EPOCHS):

        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
        )

        epoch_time = time.time() - epoch_start

        print("-" * 55)
        print(f"Epoch [{epoch + 1}/{EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy * 100:.2f}%")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy * 100:.2f}%")
        print(f"Time: {epoch_time:.2f} seconds")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

        # Save best model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_model_weights = copy.deepcopy(model.state_dict())

            torch.save(
                best_model_weights,
                CHECKPOINT_PATH,
            )

            patience_counter = 0

            print("Best model saved!")

        else:
            patience_counter += 1
            print(f"No improvement: {patience_counter}/{PATIENCE}")

        # Save training history after every epoch
        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False,
        )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    total_time = time.time() - start_time

    print("\n" + "=" * 55)
    print("MOBILENETV2 TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Checkpoint: {CHECKPOINT_PATH.resolve()}")
    print(f"Training history: {HISTORY_PATH.resolve()}")
    print(f"Total training time: {total_time / 60:.2f} minutes")

    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Peak GPU memory: {peak_memory:.2f} GB")


if __name__ == "__main__":
    main()
