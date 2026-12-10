
import pandas as pd
from mlxtend.frequent_patterns import apriori
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "outputs" / "part6_association" / "basket_table.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part6_association"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load basket data
basket = pd.read_csv(INPUT_PATH, index_col=0)

print("Basket data loaded successfully!")
print("Shape:", basket.shape)

# Convert values to boolean
basket = basket.astype(bool)

# Apply Apriori algorithm
frequent_itemsets = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

# Add itemset length
frequent_itemsets["length"] = (
    frequent_itemsets["itemsets"].apply(len)
)

# Sort by support
frequent_itemsets = frequent_itemsets.sort_values(
    by="support",
    ascending=False
)

# Convert frozensets to readable strings
frequent_itemsets["itemsets"] = (
    frequent_itemsets["itemsets"].apply(
        lambda x: ", ".join(sorted(map(str, x)))
    )
)

# Save results
output_path = OUTPUT_DIR / "frequent_itemsets.csv"
frequent_itemsets.to_csv(output_path, index=False)

print("\nFrequent Itemsets:")
print(frequent_itemsets.head(20).to_string(index=False))

print("\nTotal frequent itemsets:", len(frequent_itemsets))
print("Saved:", output_path)
