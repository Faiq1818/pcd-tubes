import cv2
import numpy as np


def global_equalize(img: np.ndarray) -> np.ndarray:
    """Baseline klasik: Global Histogram Equalization.

    Untuk citra berwarna, equalization hanya diterapkan pada kanal luminance (L)
    di ruang warna LAB agar konsisten (apple-to-apple) dengan CLAHE di equalize.py
    serta tidak menggeser warna asli dokumen.
    """
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_channel)
    return cv2.cvtColor(cv2.merge((l_eq, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
