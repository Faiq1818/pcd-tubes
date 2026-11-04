"""Peningkatan kualitas foto dokumen buram/gelap.

Pipeline: denoising -> histogram equalization (CLAHE) -> sharpening.
Hasil disimpan di direktori yang sama dengan gambar input.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from visioner.utils.auto_gamma import auto_gamma
from visioner.utils.denoise import denoise
from visioner.utils.equalize import equalize
from visioner.utils.sharpen import sharpen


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
