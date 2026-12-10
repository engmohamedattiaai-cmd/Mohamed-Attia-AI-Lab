
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part6_association" / "basket_table.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part6_association"
FIGURES_DIR = OUTPUT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load basket matrix
basket = pd.read_csv(INPUT_PATH, index_col=0)

print("Basket matrix loaded successfully!")
print("Shape:", basket.shape)

# Calculate service frequency
frequency = basket.sum(axis=0).sort_values(ascending=False)

frequency_df = frequency.reset_index()
frequency_df.columns = ["service", "customer_count"]

# Calculate percentages
frequency_df["percentage"] = (
    frequency_df["customer_count"] / len(basket) * 100
).round(2)

# Save results
output_path = OUTPUT_DIR / "service_frequency.csv"
frequency_df.to_csv(output_path, index=False)

print("\nService Frequency:")
print(frequency_df.to_string(index=False))

# Plot top services
top_services = frequency.head(15)

plt.figure(figsize=(12, 6))
top_services.sort_values().plot(kind="barh")

plt.title("Top Services by Customer Frequency")
plt.xlabel("Number of Customers")
plt.ylabel("Service")
plt.tight_layout()

plot_path = FIGURES_DIR / "service_frequency.png"
plt.savefig(plot_path, dpi=300)
plt.close()

print("\nSaved:", output_path)
print("Chart saved:", plot_path)
