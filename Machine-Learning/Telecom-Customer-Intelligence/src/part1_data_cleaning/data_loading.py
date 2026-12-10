
from pathlib import Path
import pandas as pd

# Get the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define the raw data directory
DATA_PATH = PROJECT_ROOT / "data" / "raw"


def load_datasets():
    """Load the three original datasets."""

    customers = pd.read_csv(DATA_PATH / "customers.csv")
    usage = pd.read_csv(DATA_PATH / "usage_behavior.csv")
    transactions = pd.read_csv(DATA_PATH / "service_transactions.csv")

    return customers, usage, transactions


if __name__ == "__main__":

    customers, usage, transactions = load_datasets()

    print("Datasets loaded successfully!")
    print("-" * 40)

    print("Customers shape:", customers.shape)
    print("Usage behavior shape:", usage.shape)
    print("Transactions shape:", transactions.shape)
