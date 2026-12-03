import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA = PROJECT_ROOT / "data" / "clean"
OUTPUTS = PROJECT_ROOT / "outputs"

# Load cleaned subscriber data
df = pd.read_csv(CLEAN_DATA / "subscribers_clean.csv")

print("Subscriber dataset loaded successfully!")
print("Total subscribers:", len(df))

# Select three features for customer segmentation
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

print("\nFeatures selected for clustering:")
print(features)
print("\nFeature data shape:", X.shape)
# Standardize the selected features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFeature standardization completed!")
print("Original data shape:", X.shape)
print("Scaled data shape:", X_scaled.shape)

print("\nFirst 5 standardized records:")
print(X_scaled[:5])
# Find the best number of clusters
inertia_values = []
silhouette_values = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia_values.append(kmeans.inertia_)
    silhouette_values.append(silhouette_score(X_scaled, labels))

print("\nCLUSTER EVALUATION RESULTS")

for i, k in enumerate(range(2, 9)):
    print(
        f"K={k}, "
        f"Inertia={inertia_values[i]:.2f}, "
        f"Silhouette Score={silhouette_values[i]:.4f}"
    )
    # Train final K-Means model with 4 clusters
best_k = 4

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nK-Means clustering completed!")
print("Selected number of clusters:", best_k)

print("\nSubscribers in each cluster:")
print(df["cluster"].value_counts().sort_index())
# Analyze customer segments
df["churned"] = df["churned"].astype(int)

cluster_profiles = df.groupby("cluster").agg(
    subscriber_count=("subscriber_id", "count"),
    average_tenure=("tenure_months", "mean"),
    average_viewing_hours=("hours_watched_per_week", "mean"),
    average_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

cluster_profiles["churn_rate"] *= 100

print("\nCUSTOMER SEGMENT PROFILES")
print(cluster_profiles.round(2).to_string(index=False))
# Assign meaningful names to customer segments
segment_names = {
    0: "Budget Customers",
    1: "Loyal Regular Viewers",
    2: "Premium Engaged Customers",
    3: "At-Risk New Customers"
}

df["segment_name"] = df["cluster"].map(segment_names)

print("\nCUSTOMER SEGMENT DISTRIBUTION")
print(df["segment_name"].value_counts())
# Save customer segments
OUTPUTS.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUTS / "segments.csv", index=False)

print("\nCustomer segments saved successfully!")
print("File: outputs/segments.csv")
print("Total records saved:", len(df))
# Save customer segments to CSV
# Save customer segments to CSV
df["segment_id"] = df["cluster"]

segments_output = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

output_file = OUTPUTS / "segments.csv"
segments_output.to_csv(output_file, index=False)

print("\nCustomer segments saved successfully!")
print("File location:", output_file)
print("Total records saved:", len(segments_output))
print("\nSegment columns:")
print(segments_output.columns.tolist())
# Classify a new subscriber
new_subscriber = pd.DataFrame(
    [[4, 15, 520]],
    columns=features
)

new_subscriber_scaled = scaler.transform(new_subscriber)

# Predict segment using KMeans
predicted_cluster = kmeans.predict(new_subscriber_scaled)[0]
predicted_segment = segment_names[predicted_cluster]

# Manually calculate Euclidean distance to every centroid
distances = []

for cluster_id, centroid in enumerate(kmeans.cluster_centers_):
    distance = np.sqrt(
        np.sum((new_subscriber_scaled[0] - centroid) ** 2)
    )
    distances.append(distance)

    print(
        f"Distance to Cluster {cluster_id}: {distance:.4f}"
    )

# Find the nearest centroid
nearest_cluster = np.argmin(distances)

print("\nNEW SUBSCRIBER SEGMENT PREDICTION")
print("Tenure:", 4, "months")
print("Weekly viewing hours:", 15)
print("Monthly recharge: ₹520")
print("KMeans predicted cluster:", predicted_cluster)
print("Nearest centroid cluster:", nearest_cluster)
print("Predicted segment:", predicted_segment)

print(
    "\nPrediction verified:",
    predicted_cluster == nearest_cluster
)