
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

print("PCA Analysis Started!")

# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "part5_clustering"
)

FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load scaled data
X = pd.read_csv(
    os.path.join(OUTPUT_DIR, "scaled_features.csv")
)

print("\nDataset loaded successfully!")
print("Original shape:", X.shape)

# Apply PCA
pca_full = PCA()
pca_full.fit(X)

cumulative_variance = (
    pca_full.explained_variance_ratio_.cumsum()
)

# Find components needed for 90% variance
n_components = (
    (cumulative_variance >= 0.90).argmax() + 1
)

print("\nPCA Results")
print("-----------")
print("Components needed for 90% variance:", n_components)
print(
    "Explained variance:",
    round(cumulative_variance[n_components - 1] * 100, 2),
    "%"
)

# Transform data
pca = PCA(n_components=n_components)

X_pca = pca.fit_transform(X)

print("Transformed shape:", X_pca.shape)

# Save explained variance
variance_df = pd.DataFrame({
    "Component": range(1, len(pca.explained_variance_ratio_) + 1),
    "Explained Variance Ratio": pca.explained_variance_ratio_,
    "Cumulative Variance": pca.explained_variance_ratio_.cumsum()
})

variance_df.to_csv(
    os.path.join(OUTPUT_DIR, "pca_explained_variance.csv"),
    index=False
)

# Save transformed data
pca_columns = [
    f"PC{i+1}" for i in range(X_pca.shape[1])
]

pca_df = pd.DataFrame(
    X_pca,
    columns=pca_columns
)

pca_df.to_csv(
    os.path.join(OUTPUT_DIR, "pca_transformed_data.csv"),
    index=False
)

# Select best K using original KMeans results
kmeans_results = pd.read_csv(
    os.path.join(OUTPUT_DIR, "kmeans_results.csv")
)

best_k = int(
    kmeans_results.loc[
        kmeans_results["Silhouette Score"].idxmax(),
        "K"
    ]
)

# Apply KMeans on PCA data
pca_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

pca_labels = pca_kmeans.fit_predict(X_pca)

pca_silhouette = silhouette_score(
    X_pca,
    pca_labels
)

# Compare with original KMeans
original_silhouette = float(
    kmeans_results.loc[
        kmeans_results["K"] == best_k,
        "Silhouette Score"
    ].iloc[0]
)

print("\nKMeans Comparison")
print("-----------------")
print("Selected K:", best_k)
print("Original Silhouette:", original_silhouette)
print("PCA Silhouette:", pca_silhouette)

comparison_df = pd.DataFrame([{
    "K": best_k,
    "Original Silhouette": original_silhouette,
    "PCA Silhouette": pca_silhouette
}])

comparison_df.to_csv(
    os.path.join(OUTPUT_DIR, "pca_kmeans_comparison.csv"),
    index=False
)

# Save PCA KMeans labels
pd.DataFrame({
    "customer_index": range(len(pca_labels)),
    "pca_kmeans_cluster": pca_labels
}).to_csv(
    os.path.join(OUTPUT_DIR, "pca_kmeans_labels.csv"),
    index=False
)

# Plot cumulative explained variance
plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(
    y=0.90,
    linestyle="--",
    label="90% Variance"
)

plt.axvline(
    x=n_components,
    linestyle="--",
    label=f"{n_components} Components"
)

plt.title("PCA Cumulative Explained Variance")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "pca_cumulative_variance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 2D PCA visualization
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X)

plt.figure(figsize=(10, 7))

scatter = plt.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=pca_labels,
    cmap="viridis",
    s=20,
    alpha=0.7
)

plt.title("KMeans Clusters Visualized Using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar(scatter, label="Cluster")
plt.grid(alpha=0.2)

plt.savefig(
    os.path.join(FIGURES_DIR, "pca_2d_kmeans_clusters.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nPCA files saved successfully!")
print("1. pca_explained_variance.csv")
print("2. pca_transformed_data.csv")
print("3. pca_kmeans_comparison.csv")
print("4. pca_kmeans_labels.csv")
print("5. PCA figures saved in figures folder")

print("\nPCA Analysis Completed!")

