
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = BASE_DIR / "outputs" / "part3_classification"
MODEL_DIR = BASE_DIR / "models"

CONFUSION_DIR = OUTPUT_DIR / "confusion_matrices"
CONFUSION_DIR.mkdir(parents=True, exist_ok=True)


# Load training data
print("Loading training data...")

X_train = pd.read_csv(OUTPUT_DIR / "X_train.csv")
y_train = pd.read_csv(OUTPUT_DIR / "y_train.csv").squeeze()

print("Training data loaded successfully!")
print(f"X_train shape: {X_train.shape}")


# Define all classification models
models = {
    "nobody_churns_baseline": DummyClassifier(
        strategy="most_frequent"
    ),
    "logistic_regression": None,
    "decision_tree": None,
    "svm": None,
    "knn": None,
    "naive_bayes": None,
    "random_forest": None,
    "xgboost_model": None
}


# Load saved models
for model_name in models:

    if model_name == "nobody_churns_baseline":
        continue

    model_path = MODEL_DIR / f"{model_name}.joblib"

    models[model_name] = joblib.load(model_path)


# 5-Fold Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


all_results = []


# Generate confusion matrices
for model_name, model in models.items():

    print(f"\nGenerating confusion matrix for {model_name}...")

    y_pred = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict",
        n_jobs=-1
    )

    cm = confusion_matrix(
        y_train,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    all_results.append({
        "Model": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(7, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(f"Confusion Matrix - {model_name}")

    plt.tight_layout()

    figure_path = (
        CONFUSION_DIR
        / f"{model_name}_confusion_matrix.png"
    )

    plt.savefig(figure_path, dpi=300)
    plt.close()

    print(f"Figure saved: {figure_path}")


# Save all confusion matrix values
results_df = pd.DataFrame(all_results)

results_path = CONFUSION_DIR / "confusion_matrix_results.csv"

results_df.to_csv(
    results_path,
    index=False
)

print("\nConfusion Matrix analysis completed successfully!")
print(f"Results saved: {results_path}")
print(f"Number of models evaluated: {len(results_df)}")
