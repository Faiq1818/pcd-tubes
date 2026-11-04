import cv2
import numpy as np


def auto_gamma(img: np.ndarray, target: float = 127.0) -> np.ndarray:
    """Cerahkan gambar gelap dengan koreksi gamma otomatis (lookup table numpy)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.clip(gray.mean(), 1.0, 254.0))
    if mean >= target:
        return img
    gamma = np.log(target / 255.0) / np.log(mean / 255.0)
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, lut)
