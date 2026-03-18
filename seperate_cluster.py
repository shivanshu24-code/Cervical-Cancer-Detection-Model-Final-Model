import os
import shutil
import numpy as np

paths = np.load("paths.npy", allow_pickle=True)
clusters = np.load("clusters.npy")

for i in range(3):
    os.makedirs(f"cluster_{i}", exist_ok=True)

for path, c in zip(paths, clusters):

    filename = os.path.basename(path)

    shutil.copy(path, f"cluster_{c}/{filename}")

print("Images separated into cluster folders.")