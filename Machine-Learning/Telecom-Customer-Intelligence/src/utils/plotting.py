
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def save_figure(output_path):
    """Save the current figure and close it."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figure saved successfully: {output_path}")


def plot_bar_chart(
    labels,
    values,
    title,
    xlabel,
    ylabel,
    output_path
):
    """Create and save a bar chart."""
    plt.figure(figsize=(10, 6))

    sns.barplot(x=labels, y=values)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45)

    save_figure(output_path)


def plot_line_chart(
    x_values,
    y_values,
    title,
    xlabel,
    ylabel,
    output_path
):
    """Create and save a line chart."""
    plt.figure(figsize=(10, 6))

    plt.plot(x_values, y_values, marker="o")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)

    save_figure(output_path)


def plot_confusion_matrix(
    matrix,
    labels,
    title,
    output_path
):
    """Create and save a confusion matrix heatmap."""
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    save_figure(output_path)


if __name__ == "__main__":
    print("Plotting Utility")
    print("----------------")

    plot_bar_chart(
        labels=["A", "B", "C"],
        values=[10, 20, 15],
        title="Sample Bar Chart",
        xlabel="Category",
        ylabel="Value",
        output_path="outputs/utils_test/bar_chart.png"
    )

    print("Test chart created successfully.")

