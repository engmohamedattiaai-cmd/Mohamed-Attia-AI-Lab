
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def test_linear_regression_training():
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)


def test_regression_prediction_values():
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])

    model = LinearRegression()
    model.fit(X, y)

    prediction = model.predict([[6]])

    assert np.isclose(prediction[0], 12.0)


def test_regression_metrics():
    y_true = np.array([100, 200, 300])
    y_pred = np.array([110, 190, 310])

    r2 = r2_score(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)

    assert 0 <= r2 <= 1
    assert rmse >= 0
    assert mae >= 0


def test_regression_predictions_are_finite():
    X = np.array([[1], [2], [3], [4]])
    y = np.array([10, 20, 30, 40])

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    assert np.isfinite(predictions).all()
