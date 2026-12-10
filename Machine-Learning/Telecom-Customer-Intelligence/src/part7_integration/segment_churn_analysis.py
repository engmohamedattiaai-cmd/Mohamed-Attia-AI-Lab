
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part7_integration"
    / "customers_with_segments.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part7_integration"
FIGURES_DIR = OUTPUT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load integrated dataset
df = pd.read_csv(INPUT_PATH)

print("Integrated dataset loaded!")
print("Shape:", df.shape)

# Check required columns
required_columns = ["pca_kmeans_cluster", "churn"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Calculate churn counts by segment
churn_counts = pd.crosstab(
    df["pca_kmeans_cluster"],
    df["churn"]
)

# Calculate churn rate
churn_rate = pd.crosstab(
    df["pca_kmeans_cluster"],
    df["churn"],
    normalize="index"
) * 100

# Save reports
churn_counts.to_csv(
    OUTPUT_DIR / "segment_churn_counts.csv"
)

churn_rate.to_csv(
    OUTPUT_DIR / "segment_churn_rates.csv"
)

print("\nChurn Counts by Segment:")
print(churn_counts)

print("\nChurn Rate (%) by Segment:")
print(churn_rate.round(2))

# Plot churn rate
if "Yes" in churn_rate.columns:
    plt.figure(figsize=(10, 6))

    churn_rate["Yes"].plot(
        kind="bar",
        rot=0
    )

    plt.title("Customer Churn Rate by Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Churn Rate (%)")
    plt.tight_layout()

    plot_path = FIGURES_DIR / "segment_churn_rate.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("\nChart saved:", plot_path)

print("\nAnalysis completed successfully!")
