import numpy as np

clusters = np.load("clusters.npy")
labels = np.load("labels.npy")

matrix = np.zeros((3,3), dtype=int)

for c, l in zip(clusters, labels):
    matrix[c][l] += 1

print("\nCluster vs Label Matrix\n")
print(matrix)