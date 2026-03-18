import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os


def show_attention(
        img_tensor,
        att_maps,
        class_names=None,
        save_dir="results/attention_maps",
        image_id="img",
        show=False
    ):

    os.makedirs(save_dir, exist_ok=True)

    img = img_tensor.permute(1,2,0).cpu().numpy()
    img = (img - img.min()) / (img.max() - img.min())

    att_maps = att_maps.squeeze().cpu().numpy()

    num_classes = att_maps.shape[0]

    for c in range(num_classes):

        heatmap = att_maps[c]

        heatmap = cv2.resize(heatmap, (224,224))
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

        heatmap_color = cv2.applyColorMap(
            np.uint8(255 * heatmap),
            cv2.COLORMAP_JET
        )

        overlay = 0.6 * heatmap_color + 0.4 * (img * 255).astype(np.uint8)

        # ---------- Label Name ----------
        label_name = f"class_{c}"
        if class_names:
            label_name = class_names[c]

        # ---------- Save Path ----------
        class_folder = os.path.join(save_dir, label_name)
        os.makedirs(class_folder, exist_ok=True)

        save_path = os.path.join(
            class_folder,
            f"{image_id}_{label_name}.png"
        )

        cv2.imwrite(save_path, overlay)

        # ---------- Optional Display ----------
        if show:
            plt.figure(figsize=(4,4))
            plt.title(label_name)
            plt.imshow(overlay[:,:,::-1])
            plt.axis("off")
            plt.show()
