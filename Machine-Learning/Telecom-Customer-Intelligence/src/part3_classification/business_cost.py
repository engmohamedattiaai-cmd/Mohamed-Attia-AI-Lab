
import pandas as pd
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "outputs" / "part3_classification"

CONFUSION_PATH = (
    OUTPUT_DIR
    / "confusion_matrices"
    / "confusion_matrix_results.csv"
)

RESULTS_PATH = OUTPUT_DIR / "business_cost_results.csv"


# Business cost assumptions
MISSED_CUSTOMER_COST = 1500  # EGP per missed churn customer
RETENTION_OFFER_COST = 200   # EGP per retention offer


# Load confusion matrix results
print("Loading confusion matrix results...")

if not CONFUSION_PATH.exists():
    raise FileNotFoundError(
        f"Confusion matrix results not found: {CONFUSION_PATH}"
    )

df = pd.read_csv(CONFUSION_PATH)

print("Results loaded successfully!")
print(f"Models found: {len(df)}")


# Calculate business costs
results = []

for _, row in df.iterrows():

    model = row["Model"]

    fp = int(row["FP"])
    fn = int(row["FN"])
    tp = int(row["TP"])

    # Cost of missed churn customers
    missed_customer_cost = (
        fn * MISSED_CUSTOMER_COST
    )

    # Cost of retention offers
    retention_offers_sent = tp + fp

    retention_offers_cost = (
        retention_offers_sent * RETENTION_OFFER_COST
    )

    # Total business cost
    total_cost = (
        missed_customer_cost
        + retention_offers_cost
    )

    results.append({
        "Model": model,
        "FN": fn,
        "FP": fp,
        "TP": tp,
        "Retention Offers Sent": retention_offers_sent,
        "Missed Customer Cost (EGP)": missed_customer_cost,
        "Retention Offers Cost (EGP)": retention_offers_cost,
        "Total Cost (EGP)": total_cost
    })


# Create results DataFrame
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Total Cost (EGP)",
    ascending=True
).reset_index(drop=True)


# Save results
results_df.to_csv(
    RESULTS_PATH,
    index=False
)


# Display results
print("\nBusiness Cost Comparison")
print("------------------------")

print(
    results_df.to_string(index=False)
)

print("\nBest Model Based on Business Cost:")
print(results_df.iloc[0]["Model"])

print(
    f"Minimum Total Cost: "
    f"{results_df.iloc[0]['Total Cost (EGP)']:,} EGP"
)

print("\nBusiness cost analysis completed successfully!")
print(f"Results saved to: {RESULTS_PATH}")
