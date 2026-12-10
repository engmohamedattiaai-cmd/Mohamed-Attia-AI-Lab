
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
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


# ==========================================
# 3. Identify Feature Types
# ==========================================

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()


# ==========================================
# 4. Preprocessing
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
    ],
    sparse_threshold=0
)


# ==========================================
# 5. Build Naive Bayes Model
# ==========================================

naive_bayes_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", GaussianNB())
    ]
)


# ==========================================
# 6. Train Model
# ==========================================

print("\nTraining Naive Bayes model...")

naive_bayes_model.fit(X_train, y_train)

print("Naive Bayes training completed!")


# ==========================================
# 7. Training Accuracy
# ==========================================

train_predictions = naive_bayes_model.predict(X_train)

train_accuracy = (
    train_predictions == y_train
).mean()

print("\nTraining Accuracy:", round(train_accuracy, 4))


# ==========================================
# 8. Save Model
# ==========================================

model_path = MODEL_DIR / "naive_bayes.joblib"

joblib.dump(naive_bayes_model, model_path)

print("\nModel saved successfully!")
print("Saved path:", model_path)

print("\nNaive Bayes completed successfully!")
