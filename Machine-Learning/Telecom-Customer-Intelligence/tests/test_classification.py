
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def test_classification_training():
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)


def test_classification_prediction_classes():
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    predictions = model.predict([[1], [6]])

    assert predictions[0] == 0
    assert predictions[1] == 1


def test_classification_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    assert 0 <= accuracy <= 1
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= f1 <= 1


def test_predictions_are_valid_classes():
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    assert set(predictions).issubset({0, 1})
