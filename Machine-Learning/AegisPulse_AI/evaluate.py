
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parent

# Load test data and the trained model
test_df = pd.read_csv(BASE_DIR / "data" / "test_dataset.csv")
model = joblib.load(BASE_DIR / "models" / "model.joblib")

FEATURES = ["temperature", "power_value"]
X_test = test_df[FEATURES]
y_test = test_df["label"]

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
print("=" * 50)
print("AEGISPULSE AI - MODEL EVALUATION")
print("=" * 50)

print(f"Test samples: {len(y_test)}")
print(f"Actual anomalies: {(y_test == 1).sum()}")
print(f"Predicted anomalies: {(y_pred == 1).sum()}")

print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(
    f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}"
)
print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred, zero_division=0):.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0,
    )
)

print("Confusion Matrix:")
print("Rows = Actual, Columns = Predicted")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
