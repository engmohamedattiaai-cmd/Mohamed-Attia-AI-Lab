
from pathlib import Path
import pandas as pd

from data_loading import load_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part1_eda"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def detect_outliers(df, dataset_name):

    print("\n" + "=" * 55)
    print(f"OUTLIER ANALYSIS: {dataset_name}")
    print("=" * 55)

    numeric_df = df.select_dtypes(include="number")

    results = []

    for column in numeric_df.columns:

        data = numeric_df[column].dropna()

        if data.empty:
            continue

        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = data[
            (data < lower_bound) | (data > upper_bound)
        ]

        results.append({
            "dataset": dataset_name,
            "column": column,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": len(outliers),
            "outlier_percentage": (
                len(outliers) / len(data)
            ) * 100
        })

        print(f"\nColumn: {column}")
        print(f"Outliers: {len(outliers)}")
        print(f"Percentage: {len(outliers) / len(data) * 100:.2f}%")

    return results


if __name__ == "__main__":

    customers, usage_behavior, service_transactions = load_datasets()

    datasets = {
        "customers": customers,
        "usage_behavior": usage_behavior,
        "service_transactions": service_transactions
    }

    all_results = []

    for name, df in datasets.items():
        results = detect_outliers(df, name)
        all_results.extend(results)

    report = pd.DataFrame(all_results)

    output_file = OUTPUT_PATH / "outlier_report.csv"
    report.to_csv(output_file, index=False)

    print("\nOutlier Detection Completed!")
    print(f"Report saved: {output_file}")
