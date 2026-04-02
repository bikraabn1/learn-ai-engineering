import pandas as pd
import matplotlib.pyplot as plt

from yellowbrick.cluster import KElbowVisualizer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

df = pd.read_csv('https://raw.githubusercontent.com/dicodingacademy/dicoding_dataset/main/ML%20Pemula/Mall_Customers.csv')

# visualizer = KElbowVisualizer()
dbscan = DBSCAN()

X = df.iloc[:, [3,4]].values

k = 4

kmeans = KMeans(n_clusters=k, random_state=42)

kmeans.fit(X)
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

plt.figure(figsize=(12, 8))

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=50, alpha=0.6, edgecolors='w', marker='o')

plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, marker='X', label='Centroids')

for i, centroids in enumerate(centroids) :
    plt.text(centroids[0], centroids[1], f"Centroid {i + 1}", color='red', fontsize=12, ha='center', va='center')
    
plt.title('Visualisasi Cluster dengan Centroid')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1 - 100)')
plt.legend()

plt.show() 