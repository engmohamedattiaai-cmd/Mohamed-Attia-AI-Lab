
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

print("Elbow Method Started!")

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

# Test K values
k_values = range(2, 9)
inertia_values = []

print("\nCalculating Inertia...")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X)

    inertia = kmeans.inertia_
    inertia_values.append(inertia)

    print(f"K={k} | Inertia={inertia:.4f}")

# Save results
results_df = pd.DataFrame({
    "K": list(k_values),
    "Inertia": inertia_values
})

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "elbow_method_results.csv"
    ),
    index=False
)

# Plot Elbow Method
plt.figure(figsize=(10, 6))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.savefig(
    os.path.join(
        FIGURES_DIR,
        "elbow_method_standalone.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nResults saved successfully!")
print("CSV: elbow_method_results.csv")
print("Figure: figures/elbow_method_standalone.png")

print("\nElbow Method Completed!")

