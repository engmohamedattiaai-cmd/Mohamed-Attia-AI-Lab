
import numpy as np
import pytest

from numerical.differentiation import calculate_rate_of_change
from numerical.integration import trapezoidal_integration
from numerical.error_metrics import calculate_error_metrics


def test_rate_of_change():
    values = [0, 2, 4, 6]
    result = calculate_rate_of_change(values, time_step=1)

    assert np.allclose(result, [2, 2, 2, 2])


def test_trapezoidal_integration():
    # Integral of y = 2 over the interval from 0 to 2 equals 4
    result = trapezoidal_integration([2, 2, 2], time_step=1)

    assert result == pytest.approx(4.0)


def test_error_metrics():
    result = calculate_error_metrics([1, 2, 3], [1, 2, 4])

    assert result["MAE"] == pytest.approx(1 / 3)
    assert result["MSE"] == pytest.approx(1 / 3)
    assert result["RMSE"] == pytest.approx(np.sqrt(1 / 3))


def test_invalid_time_step():
    with pytest.raises(ValueError):
        calculate_rate_of_change([1, 2], time_step=0)
