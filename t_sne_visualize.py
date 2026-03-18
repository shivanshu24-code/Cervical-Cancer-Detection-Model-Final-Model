import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torchvision import transforms
import os

from dataset import CervicalDataset
from model import CNN_ViT_Fusion

device = "cuda" if torch.cuda.is_available() else "cpu"

# dataset root
DATA_ROOT = r"c:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"

# validation transform (same as training)
val_tf = transforms.Compose([
    transforms.Resize((320,320)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# load dataset correctly
dataset = CervicalDataset(os.path.join(DATA_ROOT, "validation"), val_tf)

print("Dataset size:", len(dataset))

loader = DataLoader(dataset, batch_size=32, shuffle=False)

# load model
model = CNN_ViT_Fusion().to(device)
model.load_state_dict(torch.load("phase2_multi_area_tuned_3.pth", map_location=device))
model.eval()

features = []
labels = []

with torch.no_grad():
    for imgs, lbls in loader:

        imgs = imgs.to(device)

        logits, feats = model(imgs, return_features=True)

        features.append(feats.cpu())
        labels.append(lbls)

features = torch.cat(features).numpy()
labels = torch.cat(labels).numpy()

# limit samples for faster t-SNE
features = features[:1000]
labels = labels[:1000]

# run TSNE
tsne = TSNE(n_components=2, perplexity=30)
emb = tsne.fit_transform(features)

# plot
plt.figure(figsize=(8,6))

colors = ["red","green","blue"]

for i in range(3):
    idx = labels == i
    plt.scatter(emb[idx,0], emb[idx,1], c=colors[i], label=f"Type{i+1}", alpha=0.6)

plt.legend()
plt.title("t-SNE Feature Embedding")
plt.show()