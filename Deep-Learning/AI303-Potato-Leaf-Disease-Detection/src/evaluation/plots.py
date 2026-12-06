
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def plot_confusion_matrix(
    cm,
    class_names,
    save_path,
    title="Confusion Matrix"
):
    """Plot and save a confusion matrix."""

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm = np.asarray(cm)

    fig, ax = plt.subplots(figsize=(8, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Confusion matrix saved: {save_path}")


def plot_training_history(
    history,
    save_dir,
    model_name="model"
):
    """
    Plot training and validation loss and accuracy.

    history can be:
    - A CSV file path
    - A pandas DataFrame
    - A dictionary containing training history
    """

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(history, (str, Path)):
        history = pd.read_csv(history)
    elif isinstance(history, dict):
        history = pd.DataFrame(history)

    required_columns = {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    }

    missing = required_columns - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing history columns: {sorted(missing)}"
        )

    epochs = range(1, len(history) + 1)

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, history["train_loss"], label="Training Loss")
    ax.plot(epochs, history["val_loss"], label="Validation Loss")

    ax.set_title(f"{model_name} - Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    loss_path = save_dir / f"{model_name}_loss.png"
    fig.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy"
    )
    ax.plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    ax.set_title(f"{model_name} - Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    accuracy_path = save_dir / f"{model_name}_accuracy.png"
    fig.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Loss curve saved: {loss_path}")
    print(f"Accuracy curve saved: {accuracy_path}")

    return {
        "loss_plot": loss_path,
        "accuracy_plot": accuracy_path
    }
