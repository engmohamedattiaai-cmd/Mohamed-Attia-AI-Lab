
import numpy as np


def calculate_rate_of_change(values, time_step=1.0):
    """
    Calculate the rate of change using finite differences.

    values: sequence of measurements
    time_step: time between consecutive measurements
    Returns the rate of change at each point.
    """
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("At least two measurements are required.")

    if time_step <= 0:
        raise ValueError("time_step must be positive.")

    return np.gradient(values, time_step)
