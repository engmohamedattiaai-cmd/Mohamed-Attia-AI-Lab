
import os
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

print("Data Preparation Started!")

# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

RAW_DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "usage_behavior.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "part5_clustering"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(RAW_DATA_PATH)

print("\nDataset loaded successfully!")
print("Original shape:", df.shape)

# Save customer IDs separately
customer_ids = df["customer_id"].copy()

# Remove customer ID from clustering features
X = df.drop(columns=["customer_id"])

# Select numerical features
X = X.select_dtypes(include=["number"])

print("\nNumber of numerical features:", X.shape[1])
print("Features:", list(X.columns))

# Check missing values
print("\nMissing values before imputation:")
print(X.isnull().sum())

# Handle missing values using Median
imputer = SimpleImputer(strategy="median")

X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

print("\nMissing values after imputation:")
print(X_imputed.isnull().sum().sum())

# Apply StandardScaler
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_imputed)

X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

print("\nScaling completed!")
print("Scaled data shape:", X_scaled.shape)

# Save outputs
X_scaled.to_csv(
    os.path.join(OUTPUT_DIR, "scaled_features.csv"),
    index=False
)

customer_ids.to_csv(
    os.path.join(OUTPUT_DIR, "customer_ids.csv"),
    index=False
)

X_imputed.to_csv(
    os.path.join(OUTPUT_DIR, "imputed_features.csv"),
    index=False
)

print("\nFiles saved successfully!")
print("1. scaled_features.csv")
print("2. customer_ids.csv")
print("3. imputed_features.csv")

print("\nData Preparation Completed!")
