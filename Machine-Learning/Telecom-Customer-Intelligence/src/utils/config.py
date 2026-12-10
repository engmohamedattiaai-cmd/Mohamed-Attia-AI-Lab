
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Main directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

SRC_DIR = PROJECT_ROOT / "src"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

# Part output directories
PART1_OUTPUT_DIR = OUTPUTS_DIR / "part1_eda"
PART3_OUTPUT_DIR = OUTPUTS_DIR / "part3_classification"
PART4_OUTPUT_DIR = OUTPUTS_DIR / "part4_tuning"
PART5_OUTPUT_DIR = OUTPUTS_DIR / "part5_clustering"
PART6_OUTPUT_DIR = OUTPUTS_DIR / "part6_association"
PART7_OUTPUT_DIR = OUTPUTS_DIR / "part7_integration"
PART8_OUTPUT_DIR = OUTPUTS_DIR / "part8_business_report"

# Common dataset paths
CUSTOMERS_RAW_PATH = RAW_DATA_DIR / "customers.csv"
USAGE_RAW_PATH = RAW_DATA_DIR / "usage_behavior.csv"
TRANSACTIONS_RAW_PATH = RAW_DATA_DIR / "service_transactions.csv"

CUSTOMERS_CLEAN_PATH = PROCESSED_DATA_DIR / "customers_cleaned.csv"
USAGE_CLEAN_PATH = PROCESSED_DATA_DIR / "usage_behavior_cleaned.csv"
TRANSACTIONS_CLEAN_PATH = PROCESSED_DATA_DIR / "service_transactions_cleaned.csv"


def create_project_directories():
    """Create the main output and model directories."""
    for directory in [
        OUTPUTS_DIR,
        MODELS_DIR,
        PART1_OUTPUT_DIR,
        PART3_OUTPUT_DIR,
        PART4_OUTPUT_DIR,
        PART5_OUTPUT_DIR,
        PART6_OUTPUT_DIR,
        PART7_OUTPUT_DIR,
        PART8_OUTPUT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    create_project_directories()
    print("Project directories created successfully!")
    print("Project root:", PROJECT_ROOT)
