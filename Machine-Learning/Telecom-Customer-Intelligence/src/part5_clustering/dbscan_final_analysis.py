
import os
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

print("DBSCAN Final Analysis Started!")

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

# Load original data for profiling
original_path = os.path.join(
    PROJECT_ROOT, "data", "raw", "usage_behavior.csv"
)

original_df = pd.read_csv(original_path)

# Load selected EPS
results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "dbscan_results.csv")
)

valid_results = results.dropna(
    subset=["silhouette_score"]
)

if valid_results.empty:
    raise ValueError("No valid EPS configuration found.")

best_row = valid_results.loc[
    valid_results["silhouette_score"].idxmax()
]

best_eps = float(best_row["eps"])
min_samples = int(best_row["min_samples"])

print("\nSelected Parameters")
print("-------------------")
print("EPS:", best_eps)
print("Min Samples:", min_samples)

# Apply DBSCAN
dbscan = DBSCAN(
    eps=best_eps,
    min_samples=min_samples
)

labels = dbscan.fit_predict(X)

# Calculate statistics
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = int(np.sum(labels == -1))
noise_percentage = (n_noise / len(labels)) * 100

non_noise_mask = labels != -1
non_noise_labels = labels[non_noise_mask]

if n_clusters >= 2:
    silhouette = silhouette_score(
        X.loc[non_noise_mask],
        non_noise_labels
    )
else:
    silhouette = np.nan

print("\nDBSCAN Results")
print("--------------")
print("Clusters:", n_clusters)
print("Noise Points:", n_noise)
print("Noise Percentage:", round(noise_percentage, 2), "%")
print("Silhouette Score:", silhouette)

# Save labels
labels_df = pd.DataFrame({
    "customer_index": range(len(labels)),
    "dbscan_cluster": labels
})

labels_df.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_cluster_labels.csv"),
    index=False
)

# Prepare original features for profiling
profile_df = original_df.drop(
    columns=["customer_id"]
).select_dtypes(include=["number"]).copy()

imputer_values = profile_df.median()

profile_df = profile_df.fillna(imputer_values)

profile_df["dbscan_cluster"] = labels

# Cluster sizes
cluster_sizes = (
    profile_df["dbscan_cluster"]
    .value_counts()
    .sort_index()
    .rename_axis("cluster")
    .reset_index(name="customer_count")
)

cluster_sizes.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_cluster_sizes.csv"),
    index=False
)

# Cluster profiles
cluster_profiles = (
    profile_df
    .groupby("dbscan_cluster")
    .mean()
    .round(2)
)

cluster_profiles.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_cluster_profiles.csv")
)

# Extract noise customers
noise_customers = original_df.loc[
    labels == -1
].copy()

noise_customers.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_noise_customers.csv"),
    index=False
)

# Save final summary
summary_df = pd.DataFrame([{
    "eps": best_eps,
    "min_samples": min_samples,
    "n_clusters": n_clusters,
    "noise_points": n_noise,
    "noise_percentage": noise_percentage,
    "silhouette_score": silhouette
}])

summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_final_results.csv"),
    index=False
)

print("\nFiles saved successfully!")
print("1. dbscan_cluster_labels.csv")
print("2. dbscan_cluster_sizes.csv")
print("3. dbscan_cluster_profiles.csv")
print("4. dbscan_noise_customers.csv")
print("5. dbscan_final_results.csv")

print("\nDBSCAN Final Analysis Completed!")


