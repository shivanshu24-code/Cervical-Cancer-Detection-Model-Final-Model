import torch
import numpy as np
from utils.lesion_mask import LesionMaskGenerator

# Assume model outputs attention_map (H x W numpy array)

def evaluate_image(attention_map):

    lesion_generator = LesionMaskGenerator(kernel_size=5)

    mask, lesion_percent = lesion_generator.generate_mask_and_area(attention_map)

    print(f"Lesion Area: {lesion_percent:.2f}%")

    return mask, lesion_percent
