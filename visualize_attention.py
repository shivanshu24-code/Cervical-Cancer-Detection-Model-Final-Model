# visualize_attention.py

import torch
import os
from dataset import CervicalDataset
from model import CNN_MultiArea
from torchvision import transforms
from visual_attention import show_attention

device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"C:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"
MODEL_PATH = "phase1b_multi_area.pth"

class_names = ["Type_1","Type_2","Type_3"]

tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ---------- Dataset ----------
ds = CervicalDataset(os.path.join(DATA_ROOT,"validation"), tf)

# ---------- Model ----------
model = CNN_MultiArea().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ---------- Visualization Loop ----------
for i, (img, label) in enumerate(ds):

    input_tensor = img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits, selected_map, all_maps = model(input_tensor, return_attention=True)

    pred = torch.argmax(logits, dim=1).item()

    # Use selected map for visualization
    show_attention(
        img,
        selected_map,
        class_names=[class_names[pred]],
        image_id=f"img_{i}",
        show=False
    )

print("Attention maps saved")
