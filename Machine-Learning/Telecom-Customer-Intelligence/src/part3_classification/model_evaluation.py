
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, precision_score

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "outputs" / "part3_classification"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load training data only
print("Loading training data...")

X_train = pd.read_csv(OUTPUT_DIR / "X_train.csv")
y_train = pd.read_csv(OUTPUT_DIR / "y_train.csv").squeeze()

print("Training data loaded successfully!")
print("X_train shape:", X_train.shape)
print("Churn distribution:")
print(y_train.value_counts())

# Define the seven classification models
model_names = [
    "logistic_regression",
    "decision_tree",
    "svm",
    "knn",
    "naive_bayes",
    "random_forest",
    "xgboost_model"
]

# Add Nobody Churns baseline
models = {
    "nobody_churns_baseline": DummyClassifier(
        strategy="most_frequent"
    )
}

# Load trained models
for model_name in model_names:
    model_path = MODEL_DIR / f"{model_name}.joblib"
    models[model_name] = joblib.load(model_path)

# Define 5-Fold Stratified Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),
    "recall": "recall",
    "f1": "f1"
}

results = []

print("\nStarting 5-Fold Cross Validation...")

# Evaluate all models and baseline
for model_name, model in models.items():

    print(f"\nEvaluating {model_name}...")

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    results.append({
        "Model": model_name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1-Score": scores["test_f1"].mean()
    })

# Create results DataFrame
results_df = pd.DataFrame(results)

# Sort by F1-Score
results_df = results_df.sort_values(
    by="F1-Score",
    ascending=False
)

# Display results
print("\nClassification Model Comparison")
print("--------------------------------")
print(results_df.to_string(index=False))

# Save results
results_path = OUTPUT_DIR / "model_evaluation_results.csv"

results_df.to_csv(
    results_path,
    index=False
)

print("\nEvaluation completed successfully!")
print("Results saved to:", results_path)
