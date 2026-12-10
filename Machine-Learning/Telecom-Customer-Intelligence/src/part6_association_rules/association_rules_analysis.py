
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part6_association" / "association_rules.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part6_association"
FIGURES_DIR = OUTPUT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load association rules
rules = pd.read_csv(INPUT_PATH)

print("Association rules loaded successfully!")
print("Number of rules:", len(rules))

# Sort rules by lift
rules = rules.sort_values("lift", ascending=False)

# Select strong rules
strong_rules = rules[
    (rules["confidence"] >= 0.5) &
    (rules["lift"] > 1)
].copy()

# Save strong rules
output_path = OUTPUT_DIR / "strong_association_rules.csv"
strong_rules.to_csv(output_path, index=False)

print("\nStrong Association Rules:")
print(
    strong_rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(20).to_string(index=False)
)

# Plot top 10 rules by lift
top_rules = rules.head(10).copy()

top_rules["rule"] = (
    top_rules["antecedents"].astype(str) +
    " -> " +
    top_rules["consequents"].astype(str)
)

plt.figure(figsize=(12, 7))
plt.barh(top_rules["rule"], top_rules["lift"])
plt.gca().invert_yaxis()

plt.title("Top 10 Association Rules by Lift")
plt.xlabel("Lift")
plt.ylabel("Association Rule")
plt.tight_layout()

plot_path = FIGURES_DIR / "top_association_rules.png"
plt.savefig(plot_path, dpi=300)
plt.close()

print("\nStrong rules saved:", output_path)
print("Chart saved:", plot_path)
