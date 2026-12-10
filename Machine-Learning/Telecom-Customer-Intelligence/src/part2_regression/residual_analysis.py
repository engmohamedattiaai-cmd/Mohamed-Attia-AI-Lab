
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part2_regression"
FIGURES_PATH = OUTPUT_PATH / "figures"

PREDICTIONS_PATH = (
    OUTPUT_PATH / "multiple_regression_predictions.csv"
)

FIGURES_PATH.mkdir(parents=True, exist_ok=True)


# Load predictions
df = pd.read_csv(PREDICTIONS_PATH)

actual = df["actual_bill"]
predicted = df["predicted_bill"]

# Calculate residuals
residuals = actual - predicted

df["residual"] = residuals

# Save residual values
df.to_csv(
    OUTPUT_PATH / "residuals_analysis.csv",
    index=False
)

print("RESIDUAL ANALYSIS")
print("=" * 50)

print(f"Mean Residual: {residuals.mean():.2f} EGP")
print(f"Minimum Residual: {residuals.min():.2f} EGP")
print(f"Maximum Residual: {residuals.max():.2f} EGP")


# Plot 1: Residuals vs Predicted Values
plt.figure(figsize=(10, 6))

plt.scatter(
    predicted,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=2
)

plt.title("Residuals vs Predicted Monthly Bill")
plt.xlabel("Predicted Monthly Bill (EGP)")
plt.ylabel("Residuals (EGP)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "residuals_vs_predicted.png",
    dpi=300
)

plt.close()


# Plot 2: Residual Distribution
plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=30,
    edgecolor="black"
)

plt.axvline(
    x=0,
    linestyle="--",
    linewidth=2
)

plt.title("Distribution of Residuals")
plt.xlabel("Residuals (EGP)")
plt.ylabel("Frequency")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "residuals_distribution.png",
    dpi=300
)

plt.close()


print("\nResidual Analysis Completed Successfully!")
print("Residual report saved.")
print("Both figures saved successfully.")
