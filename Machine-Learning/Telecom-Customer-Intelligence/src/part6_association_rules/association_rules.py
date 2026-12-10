
import pandas as pd
from mlxtend.frequent_patterns import association_rules
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part6_association" / "frequent_itemsets.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part6_association"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load frequent itemsets
frequent_itemsets = pd.read_csv(INPUT_PATH)

print("Frequent itemsets loaded successfully!")
print("Number of itemsets:", len(frequent_itemsets))

# Convert itemset strings back to frozensets
frequent_itemsets["itemsets"] = (
    frequent_itemsets["itemsets"].apply(
        lambda x: frozenset(item.strip() for item in x.split(","))
    )
)

# Generate association rules
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.3
)

# Sort rules by lift
rules = rules.sort_values(
    by="lift",
    ascending=False
)

# Save readable output
rules["antecedents"] = rules["antecedents"].apply(
    lambda x: ", ".join(sorted(x))
)
rules["consequents"] = rules["consequents"].apply(
    lambda x: ", ".join(sorted(x))
)

output_path = OUTPUT_DIR / "association_rules.csv"
rules.to_csv(output_path, index=False)

print("\nTop Association Rules:")
print(
    rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(20).to_string(index=False)
)

print("\nTotal rules:", len(rules))
print("Saved:", output_path)

