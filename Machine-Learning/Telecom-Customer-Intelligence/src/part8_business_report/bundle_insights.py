
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part6_association"
    / "bundle_recommendations.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part8_business_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load bundle recommendations
df = pd.read_csv(INPUT_PATH)

print("Bundle recommendations loaded!")
print("Original shape:", df.shape)

# Check required columns
required_columns = [
    "recommended_bundle",
    "support",
    "confidence",
    "lift"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Rank recommendations
df = df.sort_values(
    by=["lift", "confidence", "support"],
    ascending=False
)

# Select top recommendations
top_bundles = df.head(10).copy()

# Add recommendation priority
top_bundles["priority"] = range(1, len(top_bundles) + 1)

# Save report
output_path = OUTPUT_DIR / "bundle_insights.csv"

top_bundles.to_csv(output_path, index=False)

print("\nTop Service Bundle Recommendations:")
print(
    top_bundles[
        [
            "priority",
            "recommended_bundle",
            "support",
            "confidence",
            "lift"
        ]
    ].to_string(index=False)
)

print("\nNumber of recommended bundles:", len(top_bundles))
print("Saved:", output_path)
