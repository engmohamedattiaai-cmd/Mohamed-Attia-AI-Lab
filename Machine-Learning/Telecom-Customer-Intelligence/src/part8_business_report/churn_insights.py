
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "customers_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part8_business_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load customer data
df = pd.read_csv(DATA_PATH)

print("Customer data loaded successfully!")
print("Dataset shape:", df.shape)

# Churn analysis
total_customers = len(df)
churn_counts = df["churn"].value_counts()

churned_customers = churn_counts.get("Yes", 0)
active_customers = churn_counts.get("No", 0)

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

# Business insights
insights = [
    {
        "category": "Churn",
        "metric": "Total Customers",
        "value": total_customers,
        "unit": "Customers",
        "business_insight": "Total customer base analyzed"
    },
    {
        "category": "Churn",
        "metric": "Churned Customers",
        "value": churned_customers,
        "unit": "Customers",
        "business_insight": "Customers who left the company"
    },
    {
        "category": "Churn",
        "metric": "Active Customers",
        "value": active_customers,
        "unit": "Customers",
        "business_insight": "Customers who remained with the company"
    },
    {
        "category": "Churn",
        "metric": "Churn Rate",
        "value": round(churn_rate, 2),
        "unit": "%",
        "business_insight": "Percentage of customers who churned"
    }
]

insights_df = pd.DataFrame(insights)

# Save results
output_path = OUTPUT_DIR / "churn_insights.csv"
insights_df.to_csv(output_path, index=False)

print("\nChurn Analysis")
print("----------------------")
print(f"Total Customers: {total_customers}")
print(f"Churned Customers: {churned_customers}")
print(f"Active Customers: {active_customers}")
print(f"Churn Rate: {churn_rate:.2f}%")

print("\nBusiness Recommendation:")
if churn_rate >= 20:
    print("Launch targeted customer retention campaigns.")
else:
    print("Continue monitoring churn and improve customer loyalty.")

print("\nSaved:", output_path)
