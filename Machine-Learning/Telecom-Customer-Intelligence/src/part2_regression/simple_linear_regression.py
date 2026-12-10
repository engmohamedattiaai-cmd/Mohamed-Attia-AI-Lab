
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "customers_cleaned.csv"

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part2_regression"
FIGURES_PATH = OUTPUT_PATH / "figures"

FIGURES_PATH.mkdir(parents=True, exist_ok=True)


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Simple Linear Regression Started!")
print("Dataset shape:", df.shape)


# Select Feature and Target
X = df[["data_usage_gb"]]
y = df["monthly_bill_egp"]


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# Build pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", LinearRegression())
])


# Train model
model.fit(X_train, y_train)


# Predictions
y_pred = model.predict(X_test)


# Evaluation
r2 = r2_score(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
mae = mean_absolute_error(y_test, y_pred)


# Get coefficients
regressor = model.named_steps["regressor"]

slope = regressor.coef_[0]
intercept = regressor.intercept_


print("\nModel Evaluation")
print("-------------------------")
print(f"R2 Score: {r2:.4f}")
print(f"RMSE: {rmse:.2f} EGP")
print(f"MAE: {mae:.2f} EGP")

print("\nLinear Regression Equation:")
print(f"Monthly Bill = {intercept:.2f} + ({slope:.2f} * Data Usage)")

print(f"\nSlope: {slope:.2f} EGP")
print("Interpretation:")
print(
    f"Every additional 1 GB of data usage is associated "
    f"with an estimated {slope:.2f} EGP change in monthly bill."
)


# Save metrics
metrics = pd.DataFrame([{
    "model": "Simple Linear Regression",
    "feature": "data_usage_gb",
    "target": "monthly_bill_egp",
    "R2": r2,
    "RMSE": rmse,
    "MAE": mae,
    "slope": slope,
    "intercept": intercept
}])

metrics.to_csv(
    OUTPUT_PATH / "simple_regression_metrics.csv",
    index=False
)


# Plot data and regression line
X_all = X.copy()
X_all["predicted_bill"] = model.predict(X_all)

X_sorted = X_all.sort_values("data_usage_gb")

plt.figure(figsize=(10, 6))

plt.scatter(
    X["data_usage_gb"],
    y,
    alpha=0.5,
    label="Actual Data"
)

plt.plot(
    X_sorted["data_usage_gb"],
    X_sorted["predicted_bill"],
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.title("Simple Linear Regression: Data Usage vs Monthly Bill")
plt.xlabel("Data Usage (GB)")
plt.ylabel("Monthly Bill (EGP)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "simple_linear_regression.png",
    dpi=300
)

plt.close()

print("\nSimple Linear Regression Completed!")
print("Metrics saved successfully.")
print("Figure saved successfully.")
