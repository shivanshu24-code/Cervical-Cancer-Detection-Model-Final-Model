import numpy as np
from sklearn.cluster import KMeans

features = np.load("features.npy")

kmeans = KMeans(n_clusters=3, random_state=0)

clusters = kmeans.fit_predict(features)

np.save("clusters.npy", clusters)

print("Clustering complete.")