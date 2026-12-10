
import os
import pandas as pd

from sklearn.cluster import KMeans

print("KMeans Final Clustering Started!")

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

print("\nScaled dataset loaded successfully!")
print("Dataset shape:", X.shape)

# Load KMeans evaluation results
results_path = os.path.join(
    OUTPUT_DIR, "kmeans_results.csv"
)

results = pd.read_csv(results_path)

# Select best K using Silhouette Score
best_row = results.loc[
    results["Silhouette Score"].idxmax()
]

best_k = int(best_row["K"])

print("\nBest K:", best_k)
print(
    "Best Silhouette Score:",
    best_row["Silhouette Score"]
)

# Apply final KMeans
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X)

# Save cluster labels
labels_df = pd.DataFrame({
    "customer_index": range(len(labels)),
    "cluster": labels
})

labels_path = os.path.join(
    OUTPUT_DIR, "kmeans_cluster_labels.csv"
)

labels_df.to_csv(labels_path, index=False)

# Save cluster centers
centers_df = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=X.columns
)

centers_df.index.name = "cluster"

centers_df.to_csv(
    os.path.join(OUTPUT_DIR, "kmeans_cluster_centers.csv")
)

# Display cluster sizes
cluster_sizes = labels_df["cluster"].value_counts().sort_index()

print("\nCluster Sizes")
print("-------------")
print(cluster_sizes)

print("\nFinal KMeans model completed!")
print("Labels saved: kmeans_cluster_labels.csv")
print("Centers saved: kmeans_cluster_centers.csv")

print("\nKMeans Final Clustering Completed!")

