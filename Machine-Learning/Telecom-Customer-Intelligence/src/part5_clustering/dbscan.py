
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score

print("DBSCAN Clustering Started!")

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
print("Dataset shape:", X.shape)

# Set min_samples
n_features = X.shape[1]
min_samples = 2 * n_features

print("\nMin Samples:", min_samples)

# Calculate K-distance
neighbors = NearestNeighbors(
    n_neighbors=min_samples
)

neighbors.fit(X)

distances, indices = neighbors.kneighbors(X)

k_distances = np.sort(distances[:, -1])

# Plot K-distance graph
plt.figure(figsize=(10, 6))

plt.plot(k_distances)

plt.title("DBSCAN K-Distance Graph")
plt.xlabel("Points sorted by distance")
plt.ylabel(f"Distance to {min_samples}-th nearest neighbor")
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "dbscan_k_distance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nK-distance plot saved!")

# Test EPS candidates
percentiles = [75, 80, 85, 90, 95]
eps_values = np.percentile(k_distances, percentiles)

results = []

print("\nTesting DBSCAN EPS values...")

for percentile, eps in zip(percentiles, eps_values):

    model = DBSCAN(
        eps=float(eps),
        min_samples=min_samples
    )

    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    n_noise = np.sum(labels == -1)

    noise_percentage = (n_noise / len(labels)) * 100

    score = np.nan

    non_noise_mask = labels != -1
    non_noise_labels = labels[non_noise_mask]

    if (
        n_clusters >= 2
        and len(set(non_noise_labels)) >= 2
        and len(non_noise_labels) > n_clusters
    ):
        score = silhouette_score(
            X[non_noise_mask],
            non_noise_labels
        )

    results.append({
        "percentile": percentile,
        "eps": eps,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "noise_points": n_noise,
        "noise_percentage": noise_percentage,
        "silhouette_score": score
    })

    print(
        f"EPS={eps:.6f} | "
        f"Clusters={n_clusters} | "
        f"Noise={n_noise} | "
        f"Silhouette={score:.6f}"
    )

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_results.csv"),
    index=False
)

# Select best EPS based on silhouette
valid_results = results_df.dropna(
    subset=["silhouette_score"]
)

if not valid_results.empty:

    best_row = valid_results.loc[
        valid_results["silhouette_score"].idxmax()
    ]

    print("\nBest DBSCAN Configuration")
    print("-------------------------")
    print("Best EPS:", best_row["eps"])
    print("Min Samples:", min_samples)
    print("Clusters:", best_row["n_clusters"])
    print("Noise Points:", best_row["noise_points"])
    print("Noise Percentage:", best_row["noise_percentage"])
    print("Silhouette Score:", best_row["silhouette_score"])

print("\nDBSCAN results saved!")
print("\nDBSCAN Clustering Completed!")

