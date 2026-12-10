
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customers_cleaned.csv"
)

df = pd.read_csv(DATA_PATH)

columns_to_check = ["contract_type", "gender"]

for column in columns_to_check:
    print(f"\n{'=' * 40}")
    print(f"Checking: {column}")
    print("=" * 40)

    print(df[column].value_counts(dropna=False).to_string())

    print("\nUnique values:")
    for value in df[column].dropna().unique():
        print(repr(value))
