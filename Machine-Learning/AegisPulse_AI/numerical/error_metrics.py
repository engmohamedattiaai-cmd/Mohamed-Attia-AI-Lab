
import numpy as np


def calculate_error_metrics(actual, predicted):
    """Calculate MAE, MSE, and RMSE."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have the same shape.")

    if actual.size == 0:
        raise ValueError("Input arrays cannot be empty.")

    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Inputs must contain only finite values.")

    errors = actual - predicted

    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
    }
