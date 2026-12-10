
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(PROJECT_ROOT, "outputs", "part3_classification")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "part4_tuning")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "part4_tuned")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Load test data
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).iloc[:, 0]

print("Test data loaded successfully!")
print("X_test shape:", X_test.shape)


# Load search results
grid_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "grid_search_results.csv")
)

random_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "randomized_search_results.csv")
)


# Compare validation F1 scores
grid_f1 = float(grid_results.iloc[0]["Best F1-Score"])
random_f1 = float(random_results.iloc[0]["Best_F1_Score"])

print("\nModel Selection")
print("----------------")
print("Grid Search Logistic Regression F1:", grid_f1)
print("Randomized Search Random Forest F1:", random_f1)


# Select best model using CV F1
if grid_f1 >= random_f1:
    best_model_path = os.path.join(
        MODEL_DIR,
        "logistic_regression_grid_search.joblib"
    )
    selected_model_name = "Tuned Logistic Regression"
    selected_cv_f1 = grid_f1
else:
    best_model_path = os.path.join(
        MODEL_DIR,
        "random_forest_randomized_search.joblib"
    )
    selected_model_name = "Tuned Random Forest"
    selected_cv_f1 = random_f1


print("\nSelected Model:", selected_model_name)
print("Selected CV F1-Score:", selected_cv_f1)


# Load selected model
best_model = joblib.load(best_model_path)


# Evaluate on untouched test set - once
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)


# Display metrics
print("\nFinal Test Set Evaluation")
print("-------------------------")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-Score :", round(f1, 4))


# Classification report
print("\nClassification Report")
print("---------------------")
print(classification_report(y_test, y_pred, zero_division=0))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print("----------------")
print(cm)


# Save confusion matrix figure
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

disp.plot(cmap="Blues", values_format="d")
plt.title(f"Final Test Confusion Matrix - {selected_model_name}")
plt.tight_layout()

figure_path = os.path.join(
    OUTPUT_DIR,
    "final_confusion_matrix.png"
)

plt.savefig(figure_path, dpi=300)
plt.close()


# Save final evaluation results
final_results = pd.DataFrame([{
    "Selected Model": selected_model_name,
    "CV F1-Score": selected_cv_f1,
    "Test Accuracy": accuracy,
    "Test Precision": precision,
    "Test Recall": recall,
    "Test F1-Score": f1
}])

results_path = os.path.join(
    OUTPUT_DIR,
    "final_model_evaluation.csv"
)

final_results.to_csv(results_path, index=False)


print("\nFinal evaluation saved:", results_path)
print("Confusion matrix saved:", figure_path)
print("\nFinal model testing completed successfully!")
