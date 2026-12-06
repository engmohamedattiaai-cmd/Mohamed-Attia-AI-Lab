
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
from src.models.mobilenetv2 import build_mobilenetv2


# =====================================
# CONFIGURATION
# =====================================
BATCH_SIZE = 4
IMAGE_SIZE = 160

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/mobilenetv2_best.pth"
)

RESULTS_DIR = Path("outputs/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# LOAD TEST DATA
# =====================================
def main():

    print("=" * 55)
    print("MOBILENETV2 TEST EVALUATION")
    print("=" * 55)

    print(f"Device: {DEVICE}")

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
    print("\nLoading MobileNetV2 checkpoint...")

    model = build_mobilenetv2(
        num_classes=len(class_names),
        pretrained=False,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint)
    model = model.to(DEVICE)
    model.eval()


    # =====================================
    # EVALUATION
    # =====================================
    criterion = torch.nn.CrossEntropyLoss()

    all_labels = []
    all_predictions = []

    total_loss = 0.0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())


    # =====================================
    # METRICS
    # =====================================
    test_loss = total_loss / len(test_loader.dataset)

    accuracy = accuracy_score(
        all_labels, all_predictions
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
        "Model": ["MobileNetV2"],
        "Test Loss": [test_loss],
        "Accuracy": [accuracy],
        "Precision": [precision],
        "Recall": [recall],
        "F1-Score": [f1],
    }

    pd.DataFrame(metrics).to_csv(
        RESULTS_DIR / "mobilenetv2_test_metrics.csv",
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
        RESULTS_DIR / "mobilenetv2_classification_report.csv", index_label="Class"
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

    plt.title("MobileNetV2 - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "mobilenetv2_confusion_matrix.png",
        dpi=300,
    )

    plt.close(fig)


    # =====================================
    # FINISHED
    # =====================================
    print("\nSaved evaluation files:")

    print(RESULTS_DIR / "mobilenetv2_test_metrics.csv")
    print(RESULTS_DIR / "mobilenetv2_classification_report.csv", index_label="Class")
    print(RESULTS_DIR / "mobilenetv2_confusion_matrix.png")

    print("\nMOBILENETV2 EVALUATION COMPLETED")


if __name__ == "__main__":
    main()

