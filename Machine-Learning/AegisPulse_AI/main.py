
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"

# Load the trained machine-learning model
model = joblib.load(MODEL_PATH)

# Create the API application
app = FastAPI(
    title="AegisPulse AI",
    description="IoT sensor anomaly detection API",
    version="1.0.0",
)


# Input data expected by the API
class SensorReading(BaseModel):
    temperature: float = Field(
        ..., description="Sensor temperature"
    )
    power_value: float = Field(
        ..., description="Sensor power reading"
    )


@app.get("/")
def home():
    return {
        "message": "AegisPulse AI API is running",
        "docs": "/docs",
    }


@app.post("/analyze")
def analyze_reading(reading: SensorReading):
    # Prepare the input using the same feature names as training
    features = pd.DataFrame(
        [{
            "temperature": reading.temperature,
            "power_value": reading.power_value,
        }]
    )

    # Predict: 0 = Normal, 1 = Anomaly
    prediction = int(model.predict(features)[0])

    # Estimate the model's anomaly probability
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    anomaly_index = classes.index(1)
    anomaly_probability = float(probabilities[anomaly_index])

    return {
        "temperature": reading.temperature,
        "power_value": reading.power_value,
        "prediction": prediction,
        "status": "Anomaly" if prediction == 1 else "Normal",
        "anomaly_probability": round(anomaly_probability, 4),
    }
