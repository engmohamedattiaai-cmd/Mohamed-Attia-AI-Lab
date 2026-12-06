
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "AegisPulse AI API is running"


def test_analyze_anomaly():
    response = client.post(
        "/analyze",
        json={
            "temperature": 90,
            "power_value": 300,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "Anomaly"
    assert response.json()["prediction"] == 1
