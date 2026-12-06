
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DATA_PATH = Path("data/synthetic_dataset.csv")
DATA_DIR = Path("data")

FEATURE_COLUMNS = ["temperature", "power_value"]
TARGET_COLUMN = "label"


def prepare_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Run 'python generate_data.py' first."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # Check that required columns exist
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Separate input features (X) and target labels (y)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Split: 70% training, 30% temporary data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    # Split temporary data equally into validation and testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    # Save features and labels together for each split
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train

    val_df = X_val.copy()
    val_df[TARGET_COLUMN] = y_val

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    train_df.to_csv(DATA_DIR / "train_dataset.csv", index=False)
    val_df.to_csv(DATA_DIR / "validation_dataset.csv", index=False)
    test_df.to_csv(DATA_DIR / "test_dataset.csv", index=False)

    print("Data preparation completed successfully!")
    print(f"Original dataset: {len(df)} rows")
    print(f"Training set:    {len(train_df)} rows")
    print(f"Validation set:  {len(val_df)} rows")
    print(f"Testing set:     {len(test_df)} rows")

    print("\nClass distribution:")
    print("Training:")
    print(train_df[TARGET_COLUMN].value_counts().sort_index())
    print("Validation:")
    print(val_df[TARGET_COLUMN].value_counts().sort_index())
    print("Testing:")
    print(test_df[TARGET_COLUMN].value_counts().sort_index())


if __name__ == "__main__":
    prepare_dataset()
