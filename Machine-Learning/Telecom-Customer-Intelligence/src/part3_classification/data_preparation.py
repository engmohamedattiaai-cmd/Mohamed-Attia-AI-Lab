
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "customers_cleaned.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part3_classification"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Dataset
# ==========================================

print("Loading customer dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

# Normalize contract_type categories
df["contract_type"] = (
    df["contract_type"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "monthly": "Monthly",
        "1-year": "1-Year",
        "2-year": "2-Year"
    })
)
# ==========================================
# 3. Validate Target Column
# ==========================================

if "churn" not in df.columns:
    raise ValueError("The dataset does not contain a 'churn' column.")

if "customer_id" not in df.columns:
    raise ValueError("The dataset does not contain a 'customer_id' column.")

# Remove rows with missing target values
df = df.dropna(subset=["churn"]).copy()

# Convert target labels to lowercase text
df["churn"] = df["churn"].astype(str).str.strip().str.lower()

# Convert Yes/No into 1/0
churn_mapping = {
    "yes": 1,
    "no": 0
}

df["churn"] = df["churn"].map(churn_mapping)

# Check for unexpected target values
if df["churn"].isna().any():
    raise ValueError(
        "Unexpected values found in churn column. "
        "Expected only Yes and No."
    )

df["churn"] = df["churn"].astype(int)

print("\nTarget conversion completed!")
print(df["churn"].value_counts())


# ==========================================
# 4. Separate Features and Target
# ==========================================

X = df.drop(columns=["customer_id", "churn"])

y = df["churn"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# ==========================================
# 5. Split Data (80% Train / 20% Test)
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nData splitting completed!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 6. Save Training and Testing Data
# ==========================================

X_train.to_csv(
    OUTPUT_DIR / "X_train.csv",
    index=False
)

X_test.to_csv(
    OUTPUT_DIR / "X_test.csv",
    index=False
)

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)

print("\nAll datasets saved successfully!")


# ==========================================
# 7. Final Information
# ==========================================

print("\n========== DATA PREPARATION SUMMARY ==========")

print("Total samples:", len(df))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTest set saved and will remain untouched until Part 4 ends.")

print("\nData preparation completed successfully!")
