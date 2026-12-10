
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("KMeans Clustering Started!")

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
DATA_PATH = os.path.join(
    OUTPUT_DIR, "scaled_features.csv"
)

X = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset shape:", X.shape)

# Test different K values
k_values = range(2, 9)

inertia_values = []
silhouette_values = []

results = []

print("\nTesting K values...")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X, labels)

    inertia_values.append(inertia)
    silhouette_values.append(silhouette)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.4f} | "
        f"Silhouette={silhouette:.4f}"
    )

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "kmeans_results.csv"),
    index=False
)

# Select best K using Silhouette Score
best_index = results_df["Silhouette Score"].idxmax()
best_k = int(results_df.loc[best_index, "K"])

print("\nBest K Selection")
print("----------------")
print("Best K:", best_k)
print(
    "Best Silhouette Score:",
    results_df.loc[best_index, "Silhouette Score"]
)

# Plot Elbow Method
plt.figure(figsize=(10, 6))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "elbow_method.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Plot Silhouette Scores
plt.figure(figsize=(10, 6))

plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

plt.title("Silhouette Score for Different K Values")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "silhouette_scores.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nPlots saved successfully!")
print("Results saved: kmeans_results.csv")
print("\nKMeans Clustering Completed!")
