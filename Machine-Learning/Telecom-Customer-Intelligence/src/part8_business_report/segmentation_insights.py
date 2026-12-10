
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SEGMENTS_PATH = (
    PROJECT_ROOT / "outputs" / "part5_clustering" / "customer_segments.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part8_business_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load segment profiles
df = pd.read_csv(SEGMENTS_PATH)

print("Customer segments loaded successfully!")
print("Dataset shape:", df.shape)

required_columns = [
    "cluster",
    "segment_name",
    "customer_count",
    "marketing_offer"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# Calculate segment percentages
total_customers = df["customer_count"].sum()

df["customer_percentage"] = (
    df["customer_count"] / total_customers * 100
).round(2)

# Select business insights
insights = df[
    [
        "cluster",
        "segment_name",
        "customer_count",
        "customer_percentage",
        "marketing_offer"
    ]
].copy()

# Sort by segment size
insights = insights.sort_values(
    "customer_count",
    ascending=False
)

# Save report
output_path = OUTPUT_DIR / "segmentation_insights.csv"
insights.to_csv(output_path, index=False)

print("\nSegmentation Business Insights:")
print(insights.to_string(index=False))

print("\nTotal Segmented Customers:", total_customers)
print("Number of Segments:", len(insights))

print("\nSaved:", output_path)
