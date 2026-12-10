
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

print("Silhouette Analysis Started!")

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

# Test different K values
k_values = range(2, 9)
results = []

print("\nCalculating Silhouette Scores...")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    score = silhouette_score(X, labels)

    results.append({
        "K": k,
        "Silhouette Score": score
    })

    print(f"K={k} | Silhouette Score={score:.6f}")

# Save results
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "silhouette_analysis_results.csv"),
    index=False
)

# Select best K
best_row = results_df.loc[
    results_df["Silhouette Score"].idxmax()
]

best_k = int(best_row["K"])

print("\nBest K:")
print(best_k)

print(
    "Best Silhouette Score:",
    best_row["Silhouette Score"]
)

# Fit final KMeans using best K
best_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

best_labels = best_kmeans.fit_predict(X)

# Calculate individual silhouette values
sample_scores = silhouette_samples(X, best_labels)

# Plot average scores for all K values
plt.figure(figsize=(10, 6))

plt.plot(
    results_df["K"],
    results_df["Silhouette Score"],
    marker="o"
)

plt.title("Silhouette Analysis for KMeans")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Average Silhouette Score")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(FIGURES_DIR, "silhouette_analysis.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save individual silhouette scores
sample_df = pd.DataFrame({
    "customer_index": range(len(sample_scores)),
    "cluster": best_labels,
    "silhouette_score": sample_scores
})

sample_df.to_csv(
    os.path.join(OUTPUT_DIR, "individual_silhouette_scores.csv"),
    index=False
)

print("\nFiles saved successfully!")
print("1. silhouette_analysis_results.csv")
print("2. individual_silhouette_scores.csv")
print("3. figures/silhouette_analysis.png")

print("\nSilhouette Analysis Completed!")
