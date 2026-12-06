
from pathlib import Path
import sys
import torch
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.potato_dataset import build_dataloaders
from src.models.custom_cnn import build_custom_cnn


# Settings
MODEL_NAME = "custom_cnn"
CHECKPOINT_PATH = PROJECT_ROOT / "outputs" / "checkpoints" / "custom_cnn_best.pth"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
BATCH_SIZE = 4
IMAGE_SIZE = 160
NUM_CLASSES = 3

CLASS_NAMES = ["Early_Blight", "Healthy", "Late_Blight"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    print("=" * 55)
    print("CUSTOM CNN - TEST SET EVALUATION")
    print("=" * 55)
    print(f"Device: {DEVICE}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load test dataset
    loaders = build_dataloaders(
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        num_workers=0
    )

    test_loader = loaders["Testing"]

    print(f"Test images: {len(test_loader.dataset)}")

    # Build model
    model = build_custom_cnn(num_classes=NUM_CLASSES)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    all_labels = []
    all_predictions = []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    print("\nEvaluating...")

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    # Calculate metrics
    test_loss = total_loss / len(test_loader.dataset)

    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(
        all_labels, all_predictions,
        average="weighted", zero_division=0
    )
    recall = recall_score(
        all_labels, all_predictions,
        average="weighted", zero_division=0
    )
    f1 = f1_score(
        all_labels, all_predictions,
        average="weighted", zero_division=0
    )

    print("\n" + "=" * 55)
    print("TEST RESULTS")
    print("=" * 55)
    print(f"Test Loss:  {test_loss:.4f}")
    print(f"Accuracy:   {accuracy * 100:.2f}%")
    print(f"Precision:  {precision * 100:.2f}%")
    print(f"Recall:     {recall * 100:.2f}%")
    print(f"F1-Score:   {f1 * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # Save classification report
    report_dict = classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report_dict).transpose()
    report_path = RESULTS_DIR / "custom_cnn_classification_report.csv"
    report_df.to_csv(report_path, index=True, index_label="Class")

    print(f"\nClassification Report saved: {report_path}")

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    display.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Custom CNN - Test Confusion Matrix")
    plt.tight_layout()

    cm_path = RESULTS_DIR / "custom_cnn_confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # Save metrics
    metrics = {
        "Model": MODEL_NAME,
        "Test Loss": test_loss,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }

    metrics_path = RESULTS_DIR / "custom_cnn_test_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    print("\nSaved files:")
    print(f"Metrics: {metrics_path}")
    print(f"Confusion Matrix: {cm_path}")
    print("\nEVALUATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()

