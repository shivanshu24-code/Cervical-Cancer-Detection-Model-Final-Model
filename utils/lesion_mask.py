import numpy as np
import cv2


class LesionMaskGenerator:
    """
    Converts attention maps into binary lesion masks
    and computes lesion area percentage.
    """

    def __init__(self, kernel_size=5):
        """
        kernel_size: size of morphological kernel
        """
        self.kernel_size = kernel_size
        self.kernel = np.ones((kernel_size, kernel_size), np.uint8)

    # --------------------------------------------------
    # Step 1: Normalize Attention Map
    # --------------------------------------------------
    def normalize_attention(self, attention_map):
        """
        Normalize attention map to range [0,1]
        """
        min_val = np.min(attention_map)
        max_val = np.max(attention_map)

        if max_val - min_val == 0:
            return np.zeros_like(attention_map)

        normalized = (attention_map - min_val) / (max_val - min_val)
        return normalized

    # --------------------------------------------------
    # Step 2: Apply Otsu Threshold
    # --------------------------------------------------
    def apply_otsu_threshold(self, normalized_attention):
        """
        Uses Otsu's method to automatically find threshold.
        Returns binary mask.
        """

        # Convert to 8-bit grayscale (required for Otsu)
        attention_uint8 = (normalized_attention * 255).astype(np.uint8)

        # Otsu thresholding
        _, binary_mask = cv2.threshold(
            attention_uint8,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Convert 255 → 1
        binary_mask = binary_mask // 255

        return binary_mask

    # --------------------------------------------------
    # Step 3: Morphological Cleaning
    # --------------------------------------------------
    def clean_mask(self, mask):
        """
        Removes small noise and fills small holes.
        """

        # Opening: remove small noise
        opened = cv2.morphologyEx(mask.astype(np.uint8),
                                  cv2.MORPH_OPEN,
                                  self.kernel)

        # Closing: fill small holes
        cleaned = cv2.morphologyEx(opened,
                                   cv2.MORPH_CLOSE,
                                   self.kernel)

        return cleaned

    # --------------------------------------------------
    # Step 4: Keep Largest Connected Component
    # --------------------------------------------------
    def keep_largest_component(self, mask):
        """
        Keeps only the largest connected lesion region.
        """

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        if num_labels <= 1:
            return mask

        # Ignore background (label 0)
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

        largest_component = (labels == largest_label).astype(np.uint8)

        return largest_component

    # --------------------------------------------------
    # Step 5: Compute Lesion Percentage
    # --------------------------------------------------
    def compute_lesion_percentage(self, mask):
        """
        Calculates infected area percentage.
        """

        lesion_pixels = np.sum(mask)
        total_pixels = mask.size

        percentage = (lesion_pixels / total_pixels) * 100

        return percentage

    # --------------------------------------------------
    # Full Pipeline
    # --------------------------------------------------
    def generate_mask_and_area(self, attention_map):
        """
        Complete pipeline:
        Attention → Mask → Clean → Largest Component → Area %
        """

        normalized = self.normalize_attention(attention_map)

        binary_mask = self.apply_otsu_threshold(normalized)

        cleaned_mask = self.clean_mask(binary_mask)

        final_mask = self.keep_largest_component(cleaned_mask)

        lesion_percentage = self.compute_lesion_percentage(final_mask)

        return final_mask, lesion_percentage
