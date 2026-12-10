
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part2_regression"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# Load Simple Linear Regression results
simple_file = OUTPUT_PATH / "simple_regression_metrics.csv"

simple_results = pd.read_csv(simple_file)


# Load Multiple Linear Regression predictions
multiple_file = OUTPUT_PATH / "multiple_regression_predictions.csv"

multiple_predictions = pd.read_csv(multiple_file)

y_true = multiple_predictions["actual_bill"]
y_pred = multiple_predictions["predicted_bill"]


# Evaluate Multiple Linear Regression
multiple_r2 = r2_score(y_true, y_pred)

multiple_rmse = mean_squared_error(
    y_true, y_pred
) ** 0.5

multiple_mae = mean_absolute_error(
    y_true, y_pred
)


# Create Multiple Regression results
multiple_results = pd.DataFrame([{
    "model": "Multiple Linear Regression",
    "R2": multiple_r2,
    "RMSE": multiple_rmse,
    "MAE": multiple_mae
}])


# Combine both models
simple_comparison = simple_results[
    ["model", "R2", "RMSE", "MAE"]
]

comparison = pd.concat(
    [simple_comparison, multiple_results],
    ignore_index=True
)


# Save comparison
comparison.to_csv(
    OUTPUT_PATH / "regression_comparison.csv",
    index=False
)


# Display results
print("\nREGRESSION MODELS COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nEvaluation Completed Successfully!")

print(
    "\nBest model according to R2:",
    comparison.loc[comparison["R2"].idxmax(), "model"]
)

print(
    "Best model according to RMSE:",
    comparison.loc[comparison["RMSE"].idxmin(), "model"]
)

print(
    "Best model according to MAE:",
    comparison.loc[comparison["MAE"].idxmin(), "model"]
)

print("\nResults saved in regression_comparison.csv")
