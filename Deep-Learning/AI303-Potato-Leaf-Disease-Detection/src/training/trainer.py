
import csv
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================
# 2. Imports
# ==========================================

from src.datasets.potato_dataset import build_dataloaders
from src.models.custom_cnn import build_custom_cnn
from src.models.resnet18 import build_resnet18
from src.models.mobilenetv2 import build_mobilenetv2
from src.models.dual_branch import build_dual_branch


# ==========================================
# 3. Training configuration
# ==========================================

MODEL_NAME = "custom_cnn"

NUM_CLASSES = 3

BATCH_SIZE = 4
IMAGE_SIZE = 160

EPOCHS = 10
LEARNING_RATE = 0.0001
PATIENCE = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 4. Reduce GPU memory usage
# ==========================================

if DEVICE.type == "cuda":

    torch.cuda.set_per_process_memory_fraction(
        0.65, 0
    )

    torch.backends.cudnn.benchmark = False

    print("GPU memory limit: 65%")


# ==========================================
# 5. Output directories
# ==========================================

CHECKPOINT_DIR = (
    PROJECT_ROOT / "outputs" / "checkpoints"
)

RESULTS_DIR = (
    PROJECT_ROOT / "outputs" / "results"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 6. Model selection
# ==========================================

def get_model(model_name):

    model_builders = {
        "custom_cnn": build_custom_cnn,
        "resnet18": build_resnet18,
        "mobilenetv2": build_mobilenetv2,
        "dual_branch": build_dual_branch,
    }

    if model_name not in model_builders:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if model_name == "custom_cnn":

        return build_custom_cnn(
            num_classes=NUM_CLASSES
        )

    return model_builders[model_name](
        num_classes=NUM_CLASSES,
        pretrained=True
    )


# ==========================================
# 7. Training and validation
# ==========================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        leave=False
    )

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if training:

                loss.backward()
                optimizer.step()

        current_batch_size = labels.size(0)

        total_loss += (
            loss.item() * current_batch_size
        )

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += current_batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = total_loss / total

    accuracy = correct / total

    return average_loss, accuracy


# ==========================================
# 8. Main training function
# ==========================================

def main():

    print("=" * 50)

    print(
        "POTATO LEAF DISEASE CLASSIFICATION"
    )

    print("=" * 50)

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(f"Model: {MODEL_NAME}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Image Size: {IMAGE_SIZE}")
    print(f"Epochs: {EPOCHS}")

    # Load datasets
    print("\nLoading datasets...")

    loaders = build_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0
    )

    print("\nDataset Summary:")

    for name, loader in loaders.items():

        print(
            f"{name}: {len(loader.dataset)} images"
        )

    # Build model
    print("\nBuilding model...")

    model = get_model(MODEL_NAME).to(DEVICE)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Best model tracking
    best_accuracy = -1.0

    best_weights = copy.deepcopy(
        model.state_dict()
    )

    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        CHECKPOINT_DIR /
        f"{MODEL_NAME}_best.pth"
    )

    history_path = (
        RESULTS_DIR /
        f"{MODEL_NAME}_history.csv"
    )

    # ======================================
    # 9. Training loop
    # ======================================

    for epoch in range(1, EPOCHS + 1):

        print(
            f"\nEpoch {epoch}/{EPOCHS}"
        )

        print("-" * 40)

        # Training
        train_loss, train_accuracy = run_epoch(
            model,
            loaders["Training"],
            criterion,
            optimizer
        )

        # Validation
        val_loss, val_accuracy = run_epoch(
            model,
            loaders["Validation"],
            criterion
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: "
            f"{train_accuracy * 100:.2f}%"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: "
            f"{val_accuracy * 100:.2f}%"
        )

        # Save history
        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy

        })

        # Save best model
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                best_weights,
                checkpoint_path
            )

            epochs_without_improvement = 0

            print("Best model saved!")

        else:

            epochs_without_improvement += 1

        # Save CSV results
        with open(
            history_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=history[0].keys()
            )

            writer.writeheader()

            writer.writerows(history)

        # Early stopping
        if epochs_without_improvement >= PATIENCE:

            print(
                "\nEarly stopping triggered."
            )

            break

    # ======================================
    # 10. Finish training
    # ======================================

    model.load_state_dict(
        best_weights
    )

    print("\n" + "=" * 50)

    print("TRAINING COMPLETED")

    print("=" * 50)

    print(
        f"Best Validation Accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print(
        f"Checkpoint: {checkpoint_path}"
    )

    print(
        f"Training history: {history_path}"
    )

    if DEVICE.type == "cuda":

        print(
            f"Peak GPU memory: "
            f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB"
        )


# ==========================================
# 11. Run program
# ==========================================

if __name__ == "__main__":

    main()
