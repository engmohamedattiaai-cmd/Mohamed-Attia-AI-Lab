
from pathlib import Path
import pandas as pd

from data_loading import load_datasets


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part1_eda"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def analyze_missing_values(df, dataset_name):

    print("\n" + "=" * 50)
    print(f"DATASET: {dataset_name}")
    print("=" * 50)

    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100

    report = pd.DataFrame({
        "column": df.columns,
        "missing_count": missing_count.values,
        "missing_percentage": missing_percentage.values
    })

    report = report[report["missing_count"] > 0]

    if report.empty:
        print("No missing values found.")
    else:
        print(report.to_string(index=False))

    return report


if __name__ == "__main__":

    customers, usage_behavior, service_transactions = load_datasets()

    reports = []

    datasets = {
        "customers": customers,
        "usage_behavior": usage_behavior,
        "service_transactions": service_transactions
    }

    for name, df in datasets.items():

        report = analyze_missing_values(df, name)

        if not report.empty:
            report.insert(0, "dataset", name)
            reports.append(report)

    if reports:
        final_report = pd.concat(reports, ignore_index=True)
    else:
        final_report = pd.DataFrame(
            columns=[
                "dataset",
                "column",
                "missing_count",
                "missing_percentage"
            ]
        )

    output_file = OUTPUT_PATH / "missing_values_report.csv"
    final_report.to_csv(output_file, index=False)

    print("\nMissing Values Analysis Completed!")
    print(f"Report saved: {output_file}")
