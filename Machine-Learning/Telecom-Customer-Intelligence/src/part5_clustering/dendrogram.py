
import os
import pandas as pd
import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import linkage, dendrogram

print("Dendrogram Analysis Started!")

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

# Calculate Ward Linkage
print("\nCalculating Ward Linkage...")

linked = linkage(
    X,
    method="ward",
    metric="euclidean"
)

print("Linkage calculation completed!")

# Plot dendrogram
plt.figure(figsize=(14, 7))

dendrogram(
    linked,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90,
    leaf_font_size=10,
    show_contracted=True
)

plt.title("Hierarchical Clustering Dendrogram (Ward Linkage)")
plt.xlabel("Cluster Groups")
plt.ylabel("Euclidean Distance")
plt.grid(axis="y", alpha=0.3)

# Save figure
plt.savefig(
    os.path.join(FIGURES_DIR, "dendrogram.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nDendrogram saved successfully!")
print("Output: outputs/part5_clustering/figures/dendrogram.png")

print("\nDendrogram Analysis Completed!")

