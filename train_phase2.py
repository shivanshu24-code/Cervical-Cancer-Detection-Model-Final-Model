import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import os
from dataset import CervicalDataset
from model import CNN_ViT_Fusion
from collections import Counter
import torch.nn.functional as F
device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"c:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"

train_tf = transforms.Compose([
    transforms.Resize((320,320)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((320,320)),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_ds = CervicalDataset(os.path.join(DATA_ROOT,"train"), train_tf)
labels_list = [label for _, label in train_ds]
class_counts = Counter(labels_list)

num_classes = 3
counts = torch.tensor([class_counts[i] for i in range(num_classes)], dtype=torch.float)

# ---- Smoothed inverse sqrt weights ----
class_weights = 1.0 / torch.sqrt(counts)
class_weights = class_weights / class_weights.sum() * num_classes
class_weights = class_weights.to(device)

print("Class counts:", counts)
print("Class weights:", class_weights)
val_ds = CervicalDataset(os.path.join(DATA_ROOT,"validation"), val_tf)

class SupConLoss(nn.Module):

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):

        features = F.normalize(features, dim=1)

        similarity = torch.matmul(features, features.T) / self.temperature

        labels = labels.contiguous().view(-1,1)
        mask = torch.eq(labels, labels.T).float().to(features.device)

        logits_mask = torch.ones_like(mask) - torch.eye(mask.shape[0], device=features.device)
        mask = mask * logits_mask

        exp_sim = torch.exp(similarity) * logits_mask
        log_prob = similarity - torch.log(exp_sim.sum(1, keepdim=True))

        mean_log_prob = (mask * log_prob).sum(1) / mask.sum(1)

        loss = -mean_log_prob.mean()

        return loss

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)

model = CNN_ViT_Fusion().to(device)

checkpoint = torch.load("phase2_multi_area.pth", map_location=device)
model.load_state_dict(checkpoint)

print("Loaded Phase-2 weights")

# Freeze everything
for p in model.parameters():
    p.requires_grad = False

# Unfreeze layer4
for name, param in model.cnn.named_parameters():
    if "layer4" in name:
        param.requires_grad = True

# Keep transformer + fusion trainable
for p in model.transformer.parameters():
    p.requires_grad = True
for p in model.fusion_conv.parameters():
    p.requires_grad = True
for p in model.attention.parameters():
    p.requires_grad = True
for p in model.classifier.parameters():
    p.requires_grad = True

# 🔥 LOSS
criterion = nn.CrossEntropyLoss(weight=class_weights)
supcon = SupConLoss()

# 🔥 OPTIMIZER (layer4 smaller LR)
optimizer = torch.optim.AdamW([
    {"params": model.transformer.parameters(), "lr": 1e-4},
    {"params": model.fusion_conv.parameters(), "lr": 1e-4},
    {"params": model.attention.parameters(), "lr": 1e-4},
    {"params": model.classifier.parameters(), "lr": 1e-4},
    {"params": model.cnn.layer4.parameters(), "lr": 5e-5}
])

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())



print(f"Trainable params: {trainable}")
print(f"Total params: {total}")
EPOCHS = 12

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    loop = tqdm(train_loader)

    for imgs, labels in loop:

        imgs, labels = imgs.to(device), labels.to(device)

        logits, features = model(imgs, return_features=True)

        ce_loss = criterion(logits, labels)

        con_loss = supcon(features, labels)

        loss = ce_loss + 0.1 * con_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        loop.set_description(f"Epoch {epoch+1}")
        loop.set_postfix(loss=loss.item())

    print("Avg Loss:", total_loss/len(train_loader))

torch.save(model.state_dict(),"phase2_multi_area_tuned_3.pth")
