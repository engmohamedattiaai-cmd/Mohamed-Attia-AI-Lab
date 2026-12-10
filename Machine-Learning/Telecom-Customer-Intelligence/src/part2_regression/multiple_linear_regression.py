
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "customers_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part2_regression"
MODEL_PATH = PROJECT_ROOT / "models"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
MODEL_PATH.mkdir(parents=True, exist_ok=True)


# Load data
df = pd.read_csv(DATA_PATH)

print("Multiple Linear Regression Started!")
print("Dataset shape:", df.shape)


# Select features and target
numeric_features = [
    "data_usage_gb",
    "voice_minutes",
    "sms_count",
    "num_services",
    "support_calls",
    "late_payments",
    "tenure_months"
]

categorical_features = [
    "plan",
    "has_home_internet",
    "contract_type",
    "payment_method",
    "device_type"
]

features = numeric_features + categorical_features
target = "monthly_bill_egp"

# Remove rows with missing target
df = df.dropna(subset=[target])

X = df[features]
y = df[target]


# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# Numeric preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])


# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# Build model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])


# Train
model.fit(X_train, y_train)


# Predict
y_pred = model.predict(X_test)


# Save predictions for evaluation
predictions = pd.DataFrame({
    "actual_bill": y_test.values,
    "predicted_bill": y_pred
})

predictions.to_csv(
    OUTPUT_PATH / "multiple_regression_predictions.csv",
    index=False
)


# Save trained model
joblib.dump(
    model,
    MODEL_PATH / "multiple_linear_regression.joblib"
)


print("\nTraining Completed Successfully!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features used:", len(features))
print("Predictions saved successfully!")
print("Model saved successfully!")
