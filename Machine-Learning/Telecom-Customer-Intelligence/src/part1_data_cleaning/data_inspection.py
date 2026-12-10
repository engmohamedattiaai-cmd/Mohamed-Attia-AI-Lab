
from pathlib import Path
import pandas as pd

from data_loading import load_datasets


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part1_eda"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def inspect_dataset(df, dataset_name):
    """
    Inspect a dataset without modifying its original data.
    """

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name}")
    print("=" * 60)

    # 1. Dataset shape
    print("\n1. Dataset Shape:")
    print(df.shape)

    # 2. First five rows
    print("\n2. First Five Rows:")
    print(df.head())

    # 3. Data types
    print("\n3. Data Types:")
    print(df.dtypes)

    # 4. Missing values
    print("\n4. Missing Values:")
    print(df.isnull().sum())

    # 5. Duplicate rows
    print("\n5. Duplicate Rows:")
    print(df.duplicated().sum())

    # 6. Statistical summary
    print("\n6. Statistical Summary:")
    print(df.describe(include="all").T)

    # 7. Unique values
    print("\n7. Unique Values:")
    print(df.nunique())


def create_quality_audit(datasets):
    """
    Create a data quality audit report.
    """

    audit_records = []

    for dataset_name, df in datasets.items():

        duplicate_count = df.duplicated().sum()

        for column in df.columns:

            missing_count = df[column].isnull().sum()

            audit_records.append({
                "dataset": dataset_name,
                "column": column,
                "data_type": str(df[column].dtype),
                "missing_count": missing_count,
                "missing_percentage": round(
                    (missing_count / len(df)) * 100, 2
                ),
                "unique_values": df[column].nunique(),
                "duplicate_rows_in_dataset": duplicate_count
            })

    audit_df = pd.DataFrame(audit_records)

    audit_file = OUTPUT_PATH / "data_quality_audit.csv"
    audit_df.to_csv(audit_file, index=False)

    print("\nData Quality Audit saved successfully!")
    print("File location:", audit_file)


if __name__ == "__main__":

    customers, usage, transactions = load_datasets()

    datasets = {
        "customers": customers,
        "usage_behavior": usage,
        "service_transactions": transactions
    }

    for name, df in datasets.items():
        inspect_dataset(df, name)

    create_quality_audit(datasets)
