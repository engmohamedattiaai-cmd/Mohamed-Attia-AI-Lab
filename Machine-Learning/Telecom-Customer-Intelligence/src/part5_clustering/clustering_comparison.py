
import os
import pandas as pd

from sklearn.metrics import silhouette_score

print("Clustering Comparison Started!")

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

print("\nScaled dataset loaded!")
print("Dataset shape:", X.shape)

comparison_results = []

# 1. KMeans
kmeans_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "kmeans_results.csv")
)

best_k_row = kmeans_results.loc[
    kmeans_results["Silhouette Score"].idxmax()
]

comparison_results.append({
    "Algorithm": "KMeans Original",
    "K": int(best_k_row["K"]),
    "Silhouette Score": float(
        best_k_row["Silhouette Score"]
    )
})

# 2. Hierarchical Clustering
hierarchical_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "hierarchical_results.csv")
)

for _, row in hierarchical_results.iterrows():

    comparison_results.append({
        "Algorithm": f"Hierarchical {row['Linkage']}",
        "K": int(row["K"]),
        "Silhouette Score": float(
            row["Silhouette Score"]
        )
    })

# 3. DBSCAN
dbscan_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "dbscan_final_results.csv")
)

dbscan_row = dbscan_results.iloc[0]

comparison_results.append({
    "Algorithm": "DBSCAN",
    "K": int(dbscan_row["n_clusters"]),
    "Silhouette Score": float(
        dbscan_row["silhouette_score"]
    )
})

# 4. KMeans after PCA
pca_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "pca_kmeans_comparison.csv")
)

pca_row = pca_results.iloc[0]

comparison_results.append({
    "Algorithm": "KMeans PCA",
    "K": int(pca_row["K"]),
    "Silhouette Score": float(
        pca_row["PCA Silhouette"]
    )
})

# Create comparison DataFrame
comparison_df = pd.DataFrame(comparison_results)

# Sort by Silhouette Score
comparison_df = comparison_df.sort_values(
    by="Silhouette Score",
    ascending=False
).reset_index(drop=True)

# Save comparison
comparison_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "clustering_comparison.csv"
    ),
    index=False
)

print("\nClustering Algorithms Comparison")
print("--------------------------------")
print(comparison_df.to_string(index=False))

# Select best algorithm
best_model = comparison_df.iloc[0]

print("\nBest Clustering Algorithm")
print("-------------------------")
print("Algorithm:", best_model["Algorithm"])
print("K / Clusters:", best_model["K"])
print(
    "Silhouette Score:",
    round(best_model["Silhouette Score"], 6)
)

print("\nComparison saved successfully!")
print("Output: clustering_comparison.csv")

print("\nClustering Comparison Completed!")

