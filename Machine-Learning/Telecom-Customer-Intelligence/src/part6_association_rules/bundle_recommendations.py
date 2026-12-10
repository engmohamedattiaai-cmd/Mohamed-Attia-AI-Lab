
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part6_association" / "strong_association_rules.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part6_association"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load strong association rules
rules = pd.read_csv(INPUT_PATH)

print("Strong association rules loaded!")
print("Number of rules:", len(rules))

# Sort by lift and confidence
rules = rules.sort_values(
    by=["lift", "confidence"],
    ascending=False
)

# Create bundle recommendations
recommendations = []

for _, row in rules.iterrows():
    recommendations.append({
        "recommended_bundle": str(row["antecedents"]) + " + " + str(row["consequents"]),
        "based_on_services": row["antecedents"],
        "recommended_service": row["consequents"],
        "support": row["support"],
        "confidence": row["confidence"],
        "lift": row["lift"]
    })

recommendations_df = pd.DataFrame(recommendations)

# Remove duplicate bundles
recommendations_df = recommendations_df.drop_duplicates(
    subset=["recommended_bundle"]
)

# Save recommendations
output_path = OUTPUT_DIR / "bundle_recommendations.csv"
recommendations_df.to_csv(output_path, index=False)

print("\nTop Bundle Recommendations:")
print(recommendations_df.head(20).to_string(index=False))

print("\nTotal recommendations:", len(recommendations_df))
print("Saved:", output_path)
