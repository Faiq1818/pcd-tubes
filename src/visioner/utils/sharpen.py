import cv2
import numpy as np


def sharpen(img: np.ndarray, amount: float = 1.5, sigma: float = 1.5) -> np.ndarray:
    """Pertajam dengan unsharp mask: img + amount * (img - blur)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
