import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model import CNN_ViT_Fusion

device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"c:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset\train"   # original train folder

model = CNN_ViT_Fusion().to(device)
model.load_state_dict(torch.load("phase2_multi_area_tuned_2.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((320,320)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

features = []
labels = []
paths = []

class_map = {
    "Type_1":0,
    "Type_2":1,
    "Type_3":2
}

with torch.no_grad():

    for cls in class_map:

        folder = os.path.join(DATA_ROOT, cls)

        for img_name in os.listdir(folder):

            path = os.path.join(folder, img_name)

            img = Image.open(path).convert("RGB")
            img = transform(img).unsqueeze(0).to(device)

            _, feat = model(img, return_features=True)

            features.append(feat.cpu().numpy())
            labels.append(class_map[cls])
            paths.append(path)

features = np.concatenate(features)

np.save("features.npy", features)
np.save("labels.npy", labels)
np.save("paths.npy", paths)

print("Feature extraction complete")