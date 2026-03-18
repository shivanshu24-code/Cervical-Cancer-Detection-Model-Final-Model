# evaluate.py

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# NEW IMPORTS
import torch
from utils.lesion_mask import LesionMaskGenerator
from dataset import CervicalDataset
from model import CNN_ViT_Fusion
from torchvision import transforms

# -----------------------
# Device
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------
# Paths
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_ROOT = r"C:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"
MODEL_PATH = os.path.join(BASE_DIR, "phase2_multi_area.pth")
class_names = ["Type_1","Type_2","Type_3"]

# -----------------------
# Dataset
# -----------------------
tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

ds = CervicalDataset(os.path.join(DATA_ROOT,"validation"), tf)

# -----------------------
# Model
# -----------------------
model = CNN_ViT_Fusion().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# -----------------------
# Lesion Mask Generator
# -----------------------
lesion_generator = LesionMaskGenerator()

# -----------------------
# Storage
# -----------------------
records = []

# -----------------------
# Evaluation Loop
# -----------------------
for i, (img, label) in enumerate(ds):

    input_tensor = img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits, selected_map, _ = model(input_tensor, return_attention=True)

    pred = torch.argmax(logits, dim=1).item()

    # Convert attention to numpy
    attention_np = selected_map.squeeze().cpu().numpy()

    # Generate lesion mask
    mask, lesion_percent = lesion_generator.generate_mask_and_area(attention_np)

    records.append({
        "image_id": f"img_{i}",
        "label": label,
        "pred": pred,
        "lesion_percent": lesion_percent
    })

# -----------------------
# Convert To DataFrame
# -----------------------
df = pd.DataFrame(records)

metrics_path = os.path.join(RESULTS_DIR, "metrics5.csv")
df.to_csv(metrics_path, index=False)

print("Lesion metrics saved.")

# -----------------------
# Accuracy
# -----------------------
y_true = df["label"]
y_pred = df["pred"]

acc = accuracy_score(y_true, y_pred)
print(f"Validation Accuracy: {acc:.4f}")

# -----------------------
# Confusion Matrix
# -----------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("Ground Truth")
plt.title("Confusion Matrix")
plt.tight_layout()

cm_path = os.path.join(RESULTS_DIR, "confusion5.png")
plt.savefig(cm_path, dpi=300)
plt.close()

# -----------------------
# Classification Report
# -----------------------
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()
report_path = os.path.join(RESULTS_DIR, "f1_report5.csv")
report_df.to_csv(report_path)

print("Evaluation complete")
