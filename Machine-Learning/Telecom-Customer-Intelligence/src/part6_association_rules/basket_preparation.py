
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "raw" / "service_transactions.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "part6_association"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Basket Preparation Started!")

# Load transactions
df = pd.read_csv(INPUT_FILE)

print("\nOriginal Dataset:")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Check required columns
required_columns = {"transaction_id", "service"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "Dataset must contain transaction_id and service columns."
    )

# Remove missing transaction/service records
df = df.dropna(subset=["transaction_id", "service"])

# Remove duplicate service entries within the same transaction
df = df.drop_duplicates(
    subset=["transaction_id", "service"]
)

# Create basket table: one row per transaction,
# one Boolean column per service
basket = pd.crosstab(
    df["transaction_id"],
    df["service"]
).gt(0)

# Ensure Boolean data type
basket = basket.astype(bool)

# Save basket table
output_file = OUTPUT_DIR / "basket_table.csv"
basket.to_csv(output_file)

print("\nBasket Table Created Successfully!")
print("Basket shape:", basket.shape)
print("\nFirst 5 rows:")
print(basket.head())

print("\nData Types:")
print(basket.dtypes)

print("\nNumber of Transactions:", basket.shape[0])
print("Number of Services:", basket.shape[1])

print("\nSaved to:", output_file)
