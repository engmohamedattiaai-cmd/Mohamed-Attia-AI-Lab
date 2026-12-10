
import pandas as pd
from pathlib import Path


def ensure_directory(directory_path):
    """Create a directory if it does not exist."""
    Path(directory_path).mkdir(parents=True, exist_ok=True)


def load_csv(file_path):
    """Load a CSV file into a DataFrame."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return pd.read_csv(file_path)


def save_csv(data, file_path, index=False):
    """Save a DataFrame to a CSV file."""
    file_path = Path(file_path)

    ensure_directory(file_path.parent)

    data.to_csv(file_path, index=index)

    print(f"File saved successfully: {file_path}")


def file_exists(file_path):
    """Check whether a file exists."""
    return Path(file_path).is_file()


def get_file_size(file_path):
    """Return file size in bytes."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    return file_path.stat().st_size


if __name__ == "__main__":
    print("File Handler Utility")
    print("--------------------")

    test_path = Path(__file__).resolve().parents[2] / "data" / "raw" / "customers.csv"

    print("Customers file exists:", file_exists(test_path))

    if file_exists(test_path):
        print("File size:", get_file_size(test_path), "bytes")

        df = load_csv(test_path)
        print("Loaded dataset shape:", df.shape)
