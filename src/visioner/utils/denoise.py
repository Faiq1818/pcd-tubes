import cv2
import numpy as np


def denoise(img: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Hilangkan noise dengan Non-Local Means (warna atau grayscale)."""
    if img.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, strength, 7, 21)
