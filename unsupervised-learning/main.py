from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.70, random_state=42)

kmeans = KMeans()
visualizer = KElbowVisualizer(kmeans, k=(2, 10), metric="silhouette")
visualizer.fit(X)
visualizer.show()