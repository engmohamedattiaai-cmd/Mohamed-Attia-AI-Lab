
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "multiple_linear_regression.joblib"
)

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "part2_regression"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# Load trained model
model = joblib.load(MODEL_PATH)

# Get preprocessing and regression steps
preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

# Get feature names after encoding
feature_names = preprocessor.get_feature_names_out()

# Get coefficients
coefficients = regressor.coef_

# Create results table
coefficients_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

# Sort by absolute coefficient value
coefficients_df["absolute_coefficient"] = (
    coefficients_df["coefficient"].abs()
)

coefficients_df = coefficients_df.sort_values(
    by="absolute_coefficient",
    ascending=False
)

# Save results
output_file = OUTPUT_PATH / "coefficients_analysis.csv"

coefficients_df.to_csv(output_file, index=False)


print("\nCOEFFICIENTS ANALYSIS")
print("=" * 60)

print(coefficients_df.head(10).to_string(index=False))

print("\nTOP 3 MOST INFLUENTIAL FEATURES")
print("=" * 60)

print(coefficients_df.head(3).to_string(index=False))

print("\nInterpretation:")
print("Positive coefficient: increases predicted monthly bill.")
print("Negative coefficient: decreases predicted monthly bill.")

print("\nAnalysis Completed Successfully!")
print(f"Results saved: {output_file}")
