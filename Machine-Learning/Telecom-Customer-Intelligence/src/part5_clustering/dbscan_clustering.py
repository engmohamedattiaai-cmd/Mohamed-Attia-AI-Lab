
import os
import pandas as pd

from sklearn.cluster import DBSCAN

print("DBSCAN Final Clustering Started!")

# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "part5_clustering"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load scaled data
X = pd.read_csv(
    os.path.join(OUTPUT_DIR, "scaled_features.csv")
)

print("\nDataset loaded successfully!")
print("Dataset shape:", X.shape)

# Load DBSCAN evaluation results
results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "dbscan_results.csv")
)

# Select best EPS
valid_results = results.dropna(
    subset=["silhouette_score"]
)

if valid_results.empty:
    raise ValueError("No valid DBSCAN configuration was found.")

best_row = valid_results.loc[
    valid_results["silhouette_score"].idxmax()
]

best_eps = float(best_row["eps"])
min_samples = int(best_row["min_samples"])

print("\nSelected DBSCAN Parameters")
print("--------------------------")
print("EPS:", best_eps)
print("Min Samples:", min_samples)

# Apply final DBSCAN
dbscan = DBSCAN(
    eps=best_eps,
    min_samples=min_samples
)

labels = dbscan.fit_predict(X)

# Calculate statistics
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = int((labels == -1).sum())
noise_percentage = (n_noise / len(labels)) * 100

print("\nFinal DBSCAN Results")
print("--------------------")
print("Number of clusters:", n_clusters)
print("Noise points:", n_noise)
print("Noise percentage:", round(noise_percentage, 2), "%")

# Save cluster labels
labels_df = pd.DataFrame({
    "customer_index": range(len(labels)),
    "dbscan_cluster": labels
})

labels_df.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_cluster_labels.csv"),
    index=False
)

# Save cluster sizes
cluster_sizes = (
    labels_df["dbscan_cluster"]
    .value_counts()
    .sort_index()
    .rename_axis("cluster")
    .reset_index(name="customer_count")
)

cluster_sizes.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_cluster_sizes.csv"),
    index=False
)

print("\nFiles saved successfully!")
print("1. dbscan_cluster_labels.csv")
print("2. dbscan_cluster_sizes.csv")

print("\nDBSCAN Final Clustering Completed!")
