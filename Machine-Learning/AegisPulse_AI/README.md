# AegisPulse AI

## Project Overview

AegisPulse AI is a Python-based project that analyzes simulated IoT sensor readings and detects abnormal readings using machine learning.

The project uses temperature and power measurements to classify sensor readings as either Normal or Anomaly.

**Important:** The current dataset is synthetic and is intended for educational and testing purposes. Model performance on synthetic data does not guarantee performance on real IoT devices.

## Features

- Generate synthetic IoT sensor data.
- Split data into training, validation, and test datasets.
- Apply numerical methods to sensor readings.
- Train and compare Logistic Regression and Random Forest models.
- Evaluate model performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Save and load the trained model.
- Predict anomalies through Python.
- Provide a REST API using FastAPI.
- Run automated tests using pytest.

## Project Structure

```text
AegisPulse_AI/
├── data/
├── models/
├── numerical/
├── tests/
├── generate_data.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── predict.py
├── main.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.13 or a compatible Python version.
- The packages listed in `requirements.txt`.

## Installation

Open a terminal in the project directory and activate the virtual environment.

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install -r requirements.txt
```

## Running the Project

Run the following commands from the project root, in order.

### 1. Generate the dataset

```powershell
python generate_data.py
```

### 2. Prepare the datasets

```powershell
python prepare_data.py
```

### 3. Train the machine-learning models

```powershell
python train.py
```

The selected trained model is saved in `models/model.joblib`.

### 4. Evaluate the model

```powershell
python evaluate.py
```

### 5. Run a sample prediction

```powershell
python predict.py
```

The sample in `predict.py` uses a temperature of 90 and a power value of 300.

### 6. Run numerical analysis

```powershell
python -m numerical.analyze_readings
```

## Running the API

Start the FastAPI server:

```powershell
python -m uvicorn main:app --reload
```

Open the interactive API documentation in your browser:

http://127.0.0.1:8000/docs

The API includes:

- `GET /` — checks that the API is running.
- `POST /analyze` — analyzes a sensor reading and returns its predicted status and anomaly probability.

Example request body for `POST /analyze`:

```json
{
  "temperature": 90,
  "power_value": 300
}
```

Example response:

```json
{
  "temperature": 90,
  "power_value": 300,
  "prediction": 1,
  "status": "Anomaly",
  "anomaly_probability": 1.0
}
```

The exact response depends on the trained model and the input values.

## Running Tests

Run all automated tests from the project root:

```powershell
python -m pytest -v
```

## Numerical Methods

The numerical analysis modules include:

- **Finite differences:** estimate the rate of change in temperature readings.
- **Trapezoidal integration:** estimate accumulated readings over time.
- **Error metrics:** calculate MAE, MSE, and RMSE.

The interpretation of integrated power readings depends on the units and sampling interval used.

## Limitations

- The dataset contains simulated sensor readings.
- Results may differ when real-world sensor data is used.
- The anomaly probability is a model estimate, not a guarantee that a fault exists.
- The project is an educational prototype and requires real-data validation before practical deployment.

## License

No license has been specified for this project.
## Prepared
AI Files Prepared by Eng. Mohamed Attia and Moaz Mohamed.