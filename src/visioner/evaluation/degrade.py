from typing import Literal, TypedDict

import cv2
import numpy as np

DegradePreset = Literal["ringan", "sedang", "berat"]


class DegradeConfig(TypedDict):
    gamma: float
    brightness_scale: float
    blur_ksize: int
    blur_sigma: float
    noise_sigma: float


PRESETS: dict[DegradePreset, DegradeConfig] = {
    "ringan": {
        "gamma": 1.5,
        "brightness_scale": 0.85,
        "blur_ksize": 3,
        "blur_sigma": 0.8,
        "noise_sigma": 6.0,
    },
    "sedang": {
        "gamma": 2.2,
        "brightness_scale": 0.65,
        "blur_ksize": 5,
        "blur_sigma": 1.3,
        "noise_sigma": 12.0,
    },
    "berat": {
        "gamma": 3.0,
        "brightness_scale": 0.45,
        "blur_ksize": 7,
        "blur_sigma": 2.0,
        "noise_sigma": 20.0,
    },
}


def degrade_image(
    img: np.ndarray,
    preset: DegradePreset = "sedang",
    seed: int | None = 42,
) -> np.ndarray:
    """Terapkan simulasi degradasi (kombinasi gelap, blur, dan noise) yang pixel-aligned."""
    cfg = PRESETS[preset]
    out = img.copy()

    gamma = cfg["gamma"]
    scale = cfg["brightness_scale"]
    if gamma != 1.0 or scale != 1.0:
        lut = np.clip(
            (np.linspace(0.0, 1.0, 256, dtype=np.float64) ** gamma) * scale * 255.0,
            0,
            255,
        ).astype(np.uint8)
        out = cv2.LUT(out, lut)

    ksize = cfg["blur_ksize"]
    blur_sigma = cfg["blur_sigma"]
    if ksize > 1 and blur_sigma > 0.0:
        out = cv2.GaussianBlur(out, (ksize, ksize), blur_sigma)

    noise_sigma = cfg["noise_sigma"]
    if noise_sigma > 0.0:
        noise = np.random.default_rng(seed).normal(0.0, noise_sigma, size=out.shape)
        out = np.clip(out.astype(np.float64) + noise, 0.0, 255.0).astype(np.uint8)

    return out
