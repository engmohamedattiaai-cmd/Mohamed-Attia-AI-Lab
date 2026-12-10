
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

# Load integrated data
df = pd.read_csv(INPUT_PATH)

print("Integrated dataset loaded!")
print("Shape:", df.shape)

# Select numerical features
numerical_features = [
    "age",
    "tenure_months",
    "data_usage_gb",
    "voice_minutes",
    "sms_count",
    "num_services",
    "support_calls",
    "late_payments",
    "monthly_bill_egp"
]

# Keep only available numerical features
numerical_features = [
    col for col in numerical_features
    if col in df.columns
]

# Calculate mean values by segment
profile = df.groupby("pca_kmeans_cluster")[
    numerical_features
].mean().round(2)

# Save comparison
output_path = OUTPUT_DIR / "segment_feature_comparison.csv"
profile.to_csv(output_path)

print("\nAverage Feature Values by Segment:")
print(profile)

# Plot selected features
selected_features = [
    col for col in [
        "monthly_bill_egp",
        "data_usage_gb",
        "support_calls",
        "tenure_months"
    ]
    if col in profile.columns
]

for feature in selected_features:
    plt.figure(figsize=(9, 5))

    profile[feature].plot(kind="bar", rot=0)

    plt.title(f"{feature} by Customer Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel(feature)
    plt.tight_layout()

    plot_path = FIGURES_DIR / f"{feature}_by_segment.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("Chart saved:", plot_path)

print("\nFeature comparison completed!")
print("Report saved:", output_path)
