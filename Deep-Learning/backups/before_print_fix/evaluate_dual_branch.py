
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.datasets.potato_dataset import build_dataloaders
from src.models.dual_branch import build_dual_branch


# =====================================
# CONFIGURATION
# =====================================

BATCH_SIZE = 1
IMAGE_SIZE = 224

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/dual_branch_best.pth"
)

RESULTS_DIR = Path("outputs/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# =====================================
# MAIN
# =====================================

def main():

    print("=" * 55)
    print("DUAL BRANCH TEST EVALUATION")
    print("=" * 55)

    print(f"Device: {DEVICE}")
    print(f"Mixed Precision: {USE_AMP}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # =====================================
    # LOAD TEST DATA
    # =====================================

    print("\nLoading test dataset...")

    loaders = build_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0,
    )

    test_loader = loaders["Testing"]
    class_names = test_loader.dataset.classes

    print(f"Test images: {len(test_loader.dataset)}")
    print(f"Classes: {class_names}")

    # =====================================
    # LOAD MODEL
    # =====================================

    print("\nLoading Dual Branch checkpoint...")

    model = build_dual_branch(
        num_classes=len(class_names),
        pretrained=False,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation accuracy:",
        f'{checkpoint["best_accuracy"]:.2f}%'
    )

    model = model.to(DEVICE)
    model.eval()

    # =====================================
    # EVALUATION
    # =====================================

    criterion = torch.nn.CrossEntropyLoss()

    all_labels = []
    all_predictions = []

    total_loss = 0.0

    print("\nEvaluating model...")

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(
            test_loader, start=1
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP,
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            if batch_index % 50 == 0:
                print(
                    f"Processed {batch_index}/"
                    f"{len(test_loader)} images"
                )

            del images, labels, outputs, loss

    # =====================================
    # METRICS
    # =====================================

    test_loss = total_loss / len(test_loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0,
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="weighted",
        zero_division=0,
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")

    # =====================================
    # CLASSIFICATION REPORT
    # =====================================

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print(report)

    # =====================================
    # SAVE METRICS
    # =====================================

    metrics = {
        "Model": ["Dual Branch"],
        "Test Loss": [test_loss],
        "Accuracy": [accuracy],
        "Precision": [precision],
        "Recall": [recall],
        "F1-Score": [f1],
    }

    pd.DataFrame(metrics).to_csv(
        RESULTS_DIR / "dual_branch_test_metrics.csv",
        index=False,
    )

    # =====================================
    # SAVE CLASSIFICATION REPORT
    # =====================================

    report_dict = classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        RESULTS_DIR / "dual_branch_classification_report.csv", index_label="Class"
    )

    # =====================================
    # CONFUSION MATRIX
    # =====================================

    cm = confusion_matrix(
        all_labels,
        all_predictions,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
    )

    plt.title("Dual Branch - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "dual_branch_confusion_matrix.png",
        dpi=300,
    )

    plt.close(fig)

    # =====================================
    # FINISHED
    # =====================================

    print("\nSaved evaluation files:")

    print(RESULTS_DIR / "dual_branch_test_metrics.csv")
    print(RESULTS_DIR / "dual_branch_classification_report.csv", index_label="Class")
    print(RESULTS_DIR / "dual_branch_confusion_matrix.png")

    print("\nDUAL BRANCH EVALUATION COMPLETED")


if __name__ == "__main__":
    main()

