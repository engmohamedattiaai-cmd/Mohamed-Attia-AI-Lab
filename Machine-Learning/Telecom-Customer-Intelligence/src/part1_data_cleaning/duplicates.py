
from pathlib import Path
import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part1_eda" / "duplicates"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def analyze_duplicates(df, dataset_name):
    """
    Detect and save duplicate rows without deleting them.
    """

    print("\n" + "=" * 50)
    print(f"DATASET: {dataset_name}")
    print("=" * 50)

    duplicate_mask = df.duplicated(keep=False)

    duplicate_rows = df[duplicate_mask]

    duplicate_count = df.duplicated().sum()

    print("Total rows:", len(df))
    print("Duplicate rows:", duplicate_count)
    print("Rows involved in duplicates:", len(duplicate_rows))

    if not duplicate_rows.empty:

        output_file = (
            OUTPUT_PATH / f"{dataset_name}_duplicates.csv"
        )

        duplicate_rows.to_csv(output_file, index=False)

        print("Duplicates saved:", output_file)

    else:
        print("No duplicate rows found.")

    return duplicate_count


def load_cleaned_data():
    """Load cleaned datasets."""

    customers = pd.read_csv(
        DATA_PATH / "customers_cleaned.csv"
    )

    usage = pd.read_csv(
        DATA_PATH / "usage_behavior_cleaned.csv"
    )

    transactions = pd.read_csv(
        DATA_PATH / "service_transactions_cleaned.csv"
    )

    return customers, usage, transactions


if __name__ == "__main__":

    customers, usage, transactions = load_cleaned_data()

    datasets = {
        "customers": customers,
        "usage_behavior": usage,
        "service_transactions": transactions
    }

    results = []

    for name, df in datasets.items():

        duplicate_count = analyze_duplicates(df, name)

        results.append({
            "dataset": name,
            "total_rows": len(df),
            "duplicate_count": duplicate_count
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_PATH / "duplicates_report.csv",
        index=False
    )

    print("\nDuplicate Analysis Completed!")
