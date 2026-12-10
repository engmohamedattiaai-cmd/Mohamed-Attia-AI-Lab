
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

# Billing analysis
billing_summary = df.groupby("churn").agg(
    customer_count=("customer_id", "count"),
    average_monthly_bill=("monthly_bill_egp", "mean"),
    total_monthly_billing=("monthly_bill_egp", "sum"),
    median_monthly_bill=("monthly_bill_egp", "median")
).round(2)

# Save results
output_path = OUTPUT_DIR / "billing_insights.csv"
billing_summary.to_csv(output_path)

print("\nBilling Insights by Churn Status:")
print(billing_summary)

# Overall billing metrics
print("\nOverall Billing Metrics:")
print("Average Monthly Bill:",
      round(df["monthly_bill_egp"].mean(), 2), "EGP")

print("Total Monthly Billing:",
      round(df["monthly_bill_egp"].sum(), 2), "EGP")

# Compare churned vs active customers
if "Yes" in billing_summary.index and "No" in billing_summary.index:
    churned_bill = billing_summary.loc["Yes", "average_monthly_bill"]
    active_bill = billing_summary.loc["No", "average_monthly_bill"]

    difference = churned_bill - active_bill

    print("\nAverage Bill Difference:")
    print(round(difference, 2), "EGP")

    if difference > 0:
        print("Churned customers have higher average bills.")
    elif difference < 0:
        print("Churned customers have lower average bills.")
    else:
        print("Both groups have the same average bill.")

print("\nBusiness Recommendation:")
print("Review pricing plans and offer suitable packages to customers at risk.")

print("\nSaved:", output_path)
