"""Peningkatan kualitas foto dokumen buram/gelap.

Pipeline: denoising -> histogram equalization (CLAHE) -> sharpening.
Hasil disimpan di direktori yang sama dengan gambar input.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def denoise(img: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Hilangkan noise dengan Non-Local Means (warna atau grayscale)."""
    if img.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, strength, 7, 21)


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


def auto_gamma(img: np.ndarray, target: float = 127.0) -> np.ndarray:
    """Cerahkan gambar gelap dengan koreksi gamma otomatis (lookup table numpy)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.clip(gray.mean(), 1.0, 254.0))
    if mean >= target:
        return img
    gamma = np.log(target / 255.0) / np.log(mean / 255.0)
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def sharpen(img: np.ndarray, amount: float = 1.5, sigma: float = 1.5) -> np.ndarray:
    """Pertajam dengan unsharp mask: img + amount * (img - blur)."""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def enhance(img: np.ndarray) -> dict[str, np.ndarray]:
    """Jalankan pipeline, kembalikan hasil tiap tahap."""
    step_gamma = auto_gamma(img)
    step_denoise = denoise(step_gamma)
    step_equal = equalize(step_denoise)
    step_sharp = sharpen(step_equal)
    return {
        "denoised": step_denoise,
        "equalized": step_equal,
        "final": step_sharp,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Tingkatkan kualitas foto dokumen.")
    parser.add_argument("image", type=Path, help="path gambar input")
    args = parser.parse_args()

    path: Path = args.image
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"Gagal membaca gambar: {path}", file=sys.stderr)
        return 1

    for name, result in enhance(img).items():
        out = path.with_name(f"{path.stem}_{name}{path.suffix}")
        cv2.imwrite(str(out), result)
        print(f"Tersimpan: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
