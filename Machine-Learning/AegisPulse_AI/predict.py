
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.joblib"


def predict_reading(temperature, power_value):
    model = joblib.load(MODEL_PATH)

    reading = pd.DataFrame([{
        "temperature": temperature,
        "power_value": power_value,
    }])

    prediction = int(model.predict(reading)[0])
    probabilities = model.predict_proba(reading)[0]
    classes = list(model.classes_)
    anomaly_index = classes.index(1)

    return {
        "temperature": temperature,
        "power_value": power_value,
        "prediction": prediction,
        "status": "Anomaly" if prediction == 1 else "Normal",
        "anomaly_probability": round(
            float(probabilities[anomaly_index]), 4
        ),
    }


if __name__ == "__main__":
    result = predict_reading(
        temperature=90,
        power_value=300,
    )
    print(result)
