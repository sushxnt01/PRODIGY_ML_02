import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("dataset/customer_data.csv")

# Features
X = data[['AnnualIncome', 'SpendingScore']]

# KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)

# Train model
data['Cluster'] = kmeans.fit_predict(X)

print("Customer Segmentation Completed!")

# Visualization
plt.scatter(
    data['AnnualIncome'],
    data['SpendingScore'],
    c=data['Cluster']
)

# Centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    marker='X'
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.show()