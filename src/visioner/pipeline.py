from collections.abc import Callable
from typing import NotRequired, TypedDict

import numpy as np

from visioner.utils.auto_gamma import auto_gamma
from visioner.utils.denoise import denoise
from visioner.utils.equalize import equalize
from visioner.utils.sharpen import sharpen


class StageConfig(TypedDict):
    key: str
    fn: Callable[..., np.ndarray]
    label: str
    help: str
    params: list[tuple[str, float, float, float, float]]
    default_enabled: NotRequired[bool]


class StageState(TypedDict):
    enabled: bool
    args: list[float]


PIPELINE: list[StageConfig] = [
    {
        "key": "denoise",
        "fn": denoise,
        "label": "Denoising (Non-Local Means)",
        "help": "Mengurangi noise pada foto dokumen sebelum penyesuaian kecerahan dan kontras.",
        "params": [("Strength", 0.0, 30.0, 20.0, 0.5)],
    },
    {
        "key": "gamma",
        "fn": auto_gamma,
        "label": "Koreksi gamma otomatis",
        "help": "Mencerahkan gambar gelap berdasarkan brightness rata-rata.",
        "params": [("Target brightness", 1.0, 255.0, 175.0, 1.0)],
    },
    {
        "key": "equalize",
        "fn": equalize,
        "label": "Equalization adaptif (CLAHE)",
        "help": "Menyebarkan kontras secara adaptif per tile.",
        "params": [
            ("Clip limit", 1.0, 10.0, 1.5, 0.5),
            ("Tile size", 2, 16, 8, 1),
        ],
    },
    {
        "key": "sharpen",
        "fn": sharpen,
        "label": "Penajaman (unsharp mask)",
        "help": "Mempertajam tepi dengan unsharp mask.",
        "params": [
            ("Amount", 0.0, 5.0, 1.5, 0.1),
            ("Sigma", 0.5, 5.0, 1.5, 0.1),
        ],
    },
]

STAGES: dict[str, StageConfig] = {s["key"]: s for s in PIPELINE}
DEFAULT_ORDER: list[str] = [s["key"] for s in PIPELINE]


def run_pipeline(
    img: np.ndarray, order: list[str], state: dict[str, StageState]
) -> dict[str, np.ndarray]:
    results: dict[str, np.ndarray] = {}
    current = img
    for key in order:
        stage_state = state[key]
        if not stage_state["enabled"]:
            continue
        current = STAGES[key]["fn"](current, *stage_state["args"])
        results[key] = current
    return results
