from typing import Literal

import cv2
import numpy as np

DegradePreset = Literal["dark", "blur", "dark_blur", "dark_blur_noise"]

PRESETS: dict[DegradePreset, dict[str, float | int]] = {
    "dark": {
        "gamma": 2.4,
        "brightness_scale": 0.6,
        "blur_ksize": 0,
        "blur_sigma": 0.0,
        "noise_sigma": 8.0,
    },
    "blur": {
        "gamma": 1.0,
        "brightness_scale": 1.0,
        "blur_ksize": 5,
        "blur_sigma": 1.6,
        "noise_sigma": 4.0,
    },
    "dark_blur": {
        "gamma": 2.2,
        "brightness_scale": 0.65,
        "blur_ksize": 5,
        "blur_sigma": 1.4,
        "noise_sigma": 0.0,
    },
    "dark_blur_noise": {
        "gamma": 2.2,
        "brightness_scale": 0.65,
        "blur_ksize": 5,
        "blur_sigma": 1.3,
        "noise_sigma": 12.0,
    },
}


def degrade_image(
    img: np.ndarray,
    preset: DegradePreset = "dark_blur_noise",
    seed: int | None = 42,
) -> np.ndarray:
    """Terapkan simulasi degradasi (gelap, buram, noise) yang pixel-aligned."""
    cfg = PRESETS[preset]
    out = img.copy()

    ksize = int(cfg["blur_ksize"])
    blur_sigma = float(cfg["blur_sigma"])
    if ksize > 1 and blur_sigma > 0.0:
        out = cv2.GaussianBlur(out, (ksize, ksize), blur_sigma)

    gamma = float(cfg["gamma"])
    scale = float(cfg["brightness_scale"])
    if gamma != 1.0 or scale != 1.0:
        lut = np.clip(
            (np.linspace(0.0, 1.0, 256, dtype=np.float64) ** gamma) * scale * 255.0,
            0,
            255,
        ).astype(np.uint8)
        out = cv2.LUT(out, lut)

    noise_sigma = float(cfg["noise_sigma"])
    if noise_sigma > 0.0:
        noise = np.random.default_rng(seed).normal(0.0, noise_sigma, size=out.shape)
        out = np.clip(out.astype(np.float64) + noise, 0.0, 255.0).astype(np.uint8)

    return out
