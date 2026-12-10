
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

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


# Identify feature types
numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()


# Create preprocessing pipelines
def create_preprocessor(use_scaling=False, dense=False):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if use_scaling:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_transformer = Pipeline(steps=numeric_steps)

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        sparse_threshold=0 if dense else 1
    )


# Define seven models
models = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000, random_state=42),
        True,
        False
    ),

    "decision_tree": (
        DecisionTreeClassifier(random_state=42),
        False,
        False
    ),

    "svm": (
        SVC(),
        True,
        False
    ),

    "knn": (
        KNeighborsClassifier(),
        True,
        False
    ),

    "naive_bayes": (
        GaussianNB(),
        False,
        True
    ),

    "random_forest": (
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        False,
        False
    ),

    "xgboost_model": (
        XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        ),
        False,
        False
    )
}


# Train and save all models
results = []

for model_name, (classifier, use_scaling, dense) in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", create_preprocessor(use_scaling, dense)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    train_accuracy = pipeline.score(X_train, y_train)

    model_path = MODEL_DIR / f"{model_name}.joblib"

    joblib.dump(pipeline, model_path)

    results.append({
        "Model": model_name,
        "Training Accuracy": train_accuracy
    })

    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Saved: {model_path}")


# Display summary
results_df = pd.DataFrame(results)

print("\nAll models trained successfully!")
print("\nTraining Results:")
print(results_df.to_string(index=False))


# Save training summary
summary_path = OUTPUT_DIR / "training_summary.csv"

results_df.to_csv(summary_path, index=False)

print(f"\nTraining summary saved: {summary_path}")
