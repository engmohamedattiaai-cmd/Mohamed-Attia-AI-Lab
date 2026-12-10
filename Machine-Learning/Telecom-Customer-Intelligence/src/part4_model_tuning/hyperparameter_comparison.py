
import os
import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "part4_tuning")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)


# Load results
grid_path = os.path.join(OUTPUT_DIR, "grid_search_results.csv")
random_path = os.path.join(OUTPUT_DIR, "randomized_search_results.csv")

grid_df = pd.read_csv(grid_path)
random_df = pd.read_csv(random_path)


# Extract results
grid = grid_df.iloc[0]
random = random_df.iloc[0]


# Build comparison table
comparison = pd.DataFrame([
    {
        "Search Method": "Grid Search",
        "Model": grid["Model"],
        "Best F1-Score": grid["Best F1-Score"],
        "Execution Time (Seconds)": grid["Execution Time (seconds)"],
        "Combinations": grid["Combinations"],
        "Total Fits": grid["Total Fits"]
    },
    {
        "Search Method": "Randomized Search",
        "Model": random["Model"],
        "Best F1-Score": random["Best_F1_Score"],
        "Execution Time (Seconds)": random["Execution_Time_Seconds"],
        "Combinations": random["Iterations"],
        "Total Fits": random["Total_Fits"]
    }
])


# Display comparison
print("\nHyperparameter Search Comparison")
print("--------------------------------")
print(comparison.to_string(index=False))


# Compare best F1-score
best_index = comparison["Best F1-Score"].idxmax()
best_method = comparison.loc[best_index, "Search Method"]

print("\nBest Search Method based on F1-Score:", best_method)


# Save comparison
comparison_path = os.path.join(
    OUTPUT_DIR,
    "hyperparameter_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)


# F1-score chart
plt.figure(figsize=(8, 5))
plt.bar(comparison["Search Method"], comparison["Best F1-Score"])
plt.title("Grid Search vs Randomized Search - F1-Score")
plt.xlabel("Search Method")
plt.ylabel("Best F1-Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "hyperparameter_f1_comparison.png"),
    dpi=300
)
plt.close()


# Execution time chart
plt.figure(figsize=(8, 5))
plt.bar(
    comparison["Search Method"],
    comparison["Execution Time (Seconds)"]
)
plt.title("Grid Search vs Randomized Search - Execution Time")
plt.xlabel("Search Method")
plt.ylabel("Execution Time (Seconds)")
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURES_DIR, "hyperparameter_time_comparison.png"),
    dpi=300
)
plt.close()


print("\nComparison saved:", comparison_path)
print("\nCharts saved in:", FIGURES_DIR)
print("\nHyperparameter comparison completed successfully!")

