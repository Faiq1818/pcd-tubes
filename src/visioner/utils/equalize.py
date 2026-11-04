import cv2
import numpy as np


def equalize(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Histogram equalization adaptif (CLAHE).

    Gambar berwarna hanya diproses di kanal luminance (LAB) agar warna tidak bergeser.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
