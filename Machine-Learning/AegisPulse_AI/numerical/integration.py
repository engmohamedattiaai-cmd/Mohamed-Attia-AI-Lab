
import numpy as np


def t_integration(values, time_strapezoidalep=1.0):
    """
    Approximate the integral using the trapezoidal rule.

    values: sequence of measurements
    time_step: time interval between measurements
    """
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("At least two measurements are required.")

    if time_step <= 0:
        raise ValueError("time_step must be positive.")

    return float(np.trapezoid(values, dx=time_step))
