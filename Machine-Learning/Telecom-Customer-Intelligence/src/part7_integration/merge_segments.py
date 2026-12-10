
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CUSTOMERS_PATH = PROJECT_ROOT / "data" / "processed" / "customers_cleaned.csv"
IDS_PATH = PROJECT_ROOT / "outputs" / "part5_clustering" / "customer_ids.csv"
LABELS_PATH = PROJECT_ROOT / "outputs" / "part5_clustering" / "pca_kmeans_labels.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "part7_integration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
customers = pd.read_csv(CUSTOMERS_PATH)
customer_ids = pd.read_csv(IDS_PATH)
cluster_labels = pd.read_csv(LABELS_PATH)

print("Original customers:", customers.shape)
print("Customer IDs:", customer_ids.shape)
print("Cluster labels:", cluster_labels.shape)

# Remove exact duplicate rows only
before = len(customers)
customers = customers.drop_duplicates()
print("\nExact duplicate rows removed:", before - len(customers))

# Check for conflicting duplicate customer IDs
duplicate_ids = customers[
    customers.duplicated(subset=["customer_id"], keep=False)
]

if not duplicate_ids.empty:
    print("\nCustomers with repeated IDs:")
    print(duplicate_ids.sort_values("customer_id").head(20))
    raise ValueError(
        "Some customer IDs still have different records. "
        "Review these records before merging."
    )

# Match customer IDs with cluster labels
if len(customer_ids) != len(cluster_labels):
    raise ValueError("Customer IDs and cluster labels have different row counts!")

segments = customer_ids.copy()
segments["customer_index"] = range(len(segments))

segments = segments.merge(
    cluster_labels[["customer_index", "pca_kmeans_cluster"]],
    on="customer_index",
    how="inner",
    validate="one_to_one"
)

# Merge customer data with segments
merged_data = customers.merge(
    segments[["customer_id", "pca_kmeans_cluster"]],
    on="customer_id",
    how="inner",
    validate="one_to_one"
)

# Save result
output_path = OUTPUT_DIR / "customers_with_segments.csv"
merged_data.to_csv(output_path, index=False)

print("\nIntegration completed successfully!")
print("Merged dataset shape:", merged_data.shape)

print("\nCluster distribution:")
print(merged_data["pca_kmeans_cluster"].value_counts().sort_index())

print("\nChurn distribution by cluster:")
print(
    pd.crosstab(
        merged_data["pca_kmeans_cluster"],
        merged_data["churn"]
    )
)

print("\nSaved:", output_path)
