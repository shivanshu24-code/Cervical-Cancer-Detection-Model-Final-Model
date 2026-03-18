import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
import os

from dataset import CervicalDataset
from model import CNN_ViT_Fusion

device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"c:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"

tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

ds = CervicalDataset(os.path.join(DATA_ROOT,"validation"), tf)
loader = DataLoader(ds, batch_size=32)

model = CNN_ViT_Fusion().to(device)
model.load_state_dict(torch.load("phase2_multi_area.pth",map_location=device))
model.eval()

records = []

with torch.no_grad():
    for imgs, labels in loader:

        imgs = imgs.to(device)

        logits = model(imgs)
        preds = logits.argmax(1)

        for i in range(len(labels)):
            records.append({
                "label": labels[i].item(),
                "pred": preds[i].item()
            })

RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

pd.DataFrame(records).to_csv(
    os.path.join(RESULT_DIR, "metrics5.csv"),
    index=False
)
