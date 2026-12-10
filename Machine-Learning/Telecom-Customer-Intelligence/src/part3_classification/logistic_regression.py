
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 1. Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "outputs" / "part3_classification"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Training Data
# ==========================================

print("Loading training data...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")

print("Training data loaded successfully!")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)


# ==========================================
# 3. Identify Column Types
# ==========================================

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# ==========================================
# 4. Build Preprocessing Pipelines
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 5. Build Logistic Regression Pipeline
# ==========================================

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42))
    ]
)


# ==========================================
# 6. Train Model
# ==========================================

print("\nTraining Logistic Regression model...")

logistic_model.fit(X_train, y_train)

print("Model training completed successfully!")


# ==========================================
# 7. Training Accuracy
# ==========================================

train_predictions = logistic_model.predict(X_train)

train_accuracy = (
    train_predictions == y_train
).mean()

print("\nTraining Accuracy:", round(train_accuracy, 4))


# ==========================================
# 8. Save Trained Model
# ==========================================

model_path = MODEL_DIR / "logistic_regression.joblib"

joblib.dump(logistic_model, model_path)

print("\nModel saved successfully!")
print("Saved path:", model_path)

print("\nLogistic Regression completed successfully!")
