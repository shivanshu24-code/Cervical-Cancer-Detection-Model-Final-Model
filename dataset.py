import os
from PIL import Image
from torch.utils.data import Dataset

class CervicalDataset(Dataset):
    def __init__(self, root_dir, transform=None):

        self.samples = []
        self.transform = transform

        self.class_to_idx = {
            "Type_1": 0,
            "Type_2": 1,
            "Type_3": 2
        }

        for cls in self.class_to_idx:
            cls_dir = os.path.join(root_dir, cls)

            if not os.path.isdir(cls_dir):
                continue

            for fname in os.listdir(cls_dir):
                if fname.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.samples.append(
                        (os.path.join(cls_dir, fname), self.class_to_idx[cls])
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label
