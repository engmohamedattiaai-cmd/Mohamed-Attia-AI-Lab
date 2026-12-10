
import os
import pandas as pd

print("Cluster Profiling Started!")

# Project paths
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "outputs", "part5_clustering"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load original data
DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "usage_behavior.csv"
)

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset loaded!")
print("Dataset shape:", df.shape)

# Load PCA KMeans cluster labels
labels_path = os.path.join(
    OUTPUT_DIR, "pca_kmeans_labels.csv"
)

labels_df = pd.read_csv(labels_path)

# Merge labels with original data
df["cluster"] = labels_df["pca_kmeans_cluster"]

print("\nMerged dataset shape:", df.shape)

# Select numerical features
numerical_features = (
    df.drop(columns=["customer_id", "cluster"])
    .select_dtypes(include=["number"])
    .columns
)

# Calculate cluster sizes
cluster_sizes = (
    df["cluster"]
    .value_counts()
    .sort_index()
    .rename_axis("cluster")
    .reset_index(name="customer_count")
)

cluster_sizes["percentage"] = (
    cluster_sizes["customer_count"] / len(df) * 100
).round(2)

print("\nCluster Sizes")
print("-------------")
print(cluster_sizes)

cluster_sizes.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_sizes.csv"),
    index=False
)

# Calculate cluster profiles
cluster_profiles = (
    df.groupby("cluster")[numerical_features]
    .mean()
    .round(2)
)

print("\nCluster Profiles")
print("----------------")
print(cluster_profiles)

cluster_profiles.to_csv(
    os.path.join(OUTPUT_DIR, "cluster_profiles.csv")
)

# Generate segment names and marketing offers
segment_info = {
    0: {
        "segment_name": "Social Media Users",
        "marketing_offer": "Social media data add-on package"
    },
    1: {
        "segment_name": "Frequent Callers and Travelers",
        "marketing_offer": "International calls and roaming bundle"
    },
    2: {
        "segment_name": "Heavy Digital Consumers",
        "marketing_offer": "High data, streaming and gaming package"
    },
    3: {
        "segment_name": "Light Users",
        "marketing_offer": "Affordable basic usage package"
    },
    4: {
        "segment_name": "Extreme Night Power Users",
        "marketing_offer": "Night data and calling package"
    },
    5: {
        "segment_name": "Night Data Specialists",
        "marketing_offer": "Night-time unlimited data package"
    }
}

# Create segment report
segment_rows = []

for cluster_id, profile in cluster_profiles.iterrows():

    info = segment_info.get(
        cluster_id,
        {
            "segment_name": f"Cluster {cluster_id}",
            "marketing_offer": "Personalized telecom package"
        }
    )

    row = {
        "cluster": cluster_id,
        "segment_name": info["segment_name"],
        "marketing_offer": info["marketing_offer"],
        "customer_count": int(
            cluster_sizes.loc[
                cluster_sizes["cluster"] == cluster_id,
                "customer_count"
            ].iloc[0]
        )
    }

    for feature in numerical_features:
        row[feature] = profile[feature]

    segment_rows.append(row)

segments_df = pd.DataFrame(segment_rows)

segments_df.to_csv(
    os.path.join(OUTPUT_DIR, "customer_segments.csv"),
    index=False
)

print("\nCustomer Segments")
print("-----------------")
print(
    segments_df[
        ["cluster", "segment_name", "customer_count", "marketing_offer"]
    ].to_string(index=False)
)

print("\nFiles saved successfully!")
print("1. cluster_sizes.csv")
print("2. cluster_profiles.csv")
print("3. customer_segments.csv")

print("\nCluster Profiling Completed!")

