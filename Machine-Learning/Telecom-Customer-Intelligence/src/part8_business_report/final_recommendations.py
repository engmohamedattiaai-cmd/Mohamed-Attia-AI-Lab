
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part8_business_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMERS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "customers_cleaned.csv"
)

SEGMENTS_PATH = OUTPUT_DIR / "segmentation_insights.csv"

BUNDLES_PATH = OUTPUT_DIR / "bundle_insights.csv"

# Load data
customers = pd.read_csv(CUSTOMERS_PATH)
segments = pd.read_csv(SEGMENTS_PATH)
bundles = pd.read_csv(BUNDLES_PATH)

print("All business reports loaded successfully!")

# Calculate churn rate
total_customers = len(customers)
churned_customers = (customers["churn"] == "Yes").sum()

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

# Generate recommendations
recommendations = []

recommendations.append({
    "category": "Customer Retention",
    "priority": "High",
    "recommendation": (
        f"Reduce customer churn, currently at {churn_rate:.2f}%, "
        "through targeted retention campaigns."
    )
})

recommendations.append({
    "category": "Customer Segmentation",
    "priority": "High",
    "recommendation": (
        "Use customer segments to personalize marketing campaigns "
        "and service offers."
    )
})

recommendations.append({
    "category": "Service Bundles",
    "priority": "Medium",
    "recommendation": (
        f"Use the top {len(bundles)} association-rule bundle "
        "recommendations to design cross-selling campaigns."
    )
})

recommendations.append({
    "category": "Revenue Optimization",
    "priority": "Medium",
    "recommendation": (
        "Review monthly billing patterns and provide suitable "
        "plans based on customer usage."
    )
})

recommendations.append({
    "category": "Model Monitoring",
    "priority": "High",
    "recommendation": (
        "Monitor churn prediction performance regularly and "
        "retrain models when customer behavior changes."
    )
})

recommendations_df = pd.DataFrame(recommendations)

# Save final recommendations
output_path = OUTPUT_DIR / "final_business_recommendations.csv"

recommendations_df.to_csv(output_path, index=False)

print("\nFinal Business Recommendations")
print("--------------------------------")

for _, row in recommendations_df.iterrows():
    print(f"\nPriority: {row['priority']}")
    print(f"Category: {row['category']}")
    print(row["recommendation"])

print("\nFinal Report Summary")
print("--------------------")
print("Total Customers:", total_customers)
print("Churned Customers:", churned_customers)
print(f"Churn Rate: {churn_rate:.2f}%")
print("Number of Segments:", len(segments))
print("Bundle Recommendations:", len(bundles))

print("\nSaved:", output_path)
print("\nPart 8 completed successfully!")
