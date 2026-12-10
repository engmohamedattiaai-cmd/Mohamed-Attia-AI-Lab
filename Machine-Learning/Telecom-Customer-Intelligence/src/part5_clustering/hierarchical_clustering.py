
import os
import pandas as pd

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage

print("Hierarchical Clustering Started!")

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

# Load KMeans results
results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "kmeans_results.csv")
)

# Select best K
best_row = results.loc[
    results["Silhouette Score"].idxmax()
]

best_k = int(best_row["K"])

print("\nSelected K:", best_k)

# Calculate Ward linkage
print("\nCalculating Ward Linkage...")

linked = linkage(
    X,
    method="ward",
    metric="euclidean"
)

print("Ward linkage completed!")

# Test Ward and Average linkage
linkage_methods = ["ward", "average"]

comparison_results = []
all_labels = {}

for method in linkage_methods:

    print(f"\nRunning {method} linkage...")

    model = AgglomerativeClustering(
        n_clusters=best_k,
        linkage=method
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    all_labels[method] = labels

    comparison_results.append({
        "Linkage": method,
        "K": best_k,
        "Silhouette Score": score
    })

    print("Silhouette Score:", round(score, 6))

# Save comparison
comparison_df = pd.DataFrame(comparison_results)

comparison_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hierarchical_results.csv"
    ),
    index=False
)

# Save cluster labels
labels_df = pd.DataFrame({
    "customer_index": range(len(X)),
    "ward_cluster": all_labels["ward"],
    "average_cluster": all_labels["average"]
})

labels_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hierarchical_cluster_labels.csv"
    ),
    index=False
)

print("\nResults saved successfully!")
print("1. hierarchical_results.csv")
print("2. hierarchical_cluster_labels.csv")

print("\nHierarchical Clustering Completed!")

