
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "outputs" / "part3_classification"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Load training data
print("Loading training data...")

X_train = pd.read_csv(OUTPUT_DIR / "X_train.csv")
y_train = pd.read_csv(OUTPUT_DIR / "y_train.csv").squeeze()

print("Training data loaded successfully!")


# Identify column types
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()


# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])


# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# Build XGBoost model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    ))
])


# Train model
print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

print("XGBoost training completed!")


# Training accuracy
train_accuracy = model.score(X_train, y_train)

print(f"\nTraining Accuracy: {train_accuracy:.4f}")


# Save model
model_path = MODEL_DIR / "xgboost_model.joblib"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print(f"Saved path: {model_path}")
print("\nXGBoost completed successfully!")
