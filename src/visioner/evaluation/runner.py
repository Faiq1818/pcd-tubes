import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from visioner.evaluation.metrics import (
    compute_cer,
    compute_psnr,
    compute_ssim,
    is_tesseract_available,
    run_ocr,
)
from visioner.evaluation.report import (
    render_comparison_png,
    rows_to_csv_text,
)
from visioner.pipeline import STAGES, StageState
from visioner.utils.baseline import global_equalize

STAGE_SHORT_NAMES: dict[str, str] = {
    "gamma": "Gamma",
    "denoise": "Denoise",
    "equalize": "CLAHE",
    "sharpen": "Sharpen",
}


@dataclass(frozen=True)
class DatasetSample:
    name: str
    degraded: np.ndarray
    clean: np.ndarray | None = None
    gt_text: str | None = None


@dataclass(frozen=True)
class EvaluationResult:
    image_name: str
    pipeline_label: str
    rows: list[dict[str, object]]
    csv_text: str
    visual_name: str | None = None
    visual_png: bytes | None = None


def format_pipeline_label(order: list[str], state: dict[str, StageState]) -> str:
    """Bangun label urutan tahap aktif sesuai pilihan sidebar."""
    active = [
        STAGE_SHORT_NAMES.get(key, key) for key in order if state[key]["enabled"]
    ]
    return " -> ".join(active) if active else "Tanpa tahap aktif"


def _run_custom_pipeline(
    img: np.ndarray,
    order: list[str],
    state: dict[str, StageState],
) -> tuple[np.ndarray, float]:
    """Jalankan 1 pipeline sesuai urutan, checkbox, dan slider dari sidebar."""
    current = img
    total_ms = 0.0
    ran_any = False

    for key in order:
        stage_state = state[key]
        if not stage_state["enabled"]:
            continue
        t0 = time.perf_counter()
        current = STAGES[key]["fn"](current, *stage_state["args"])
        total_ms += (time.perf_counter() - t0) * 1000.0
        ran_any = True

    if not ran_any:
        return img.copy(), 0.0
    return current, total_ms


def _resize_max_dim(img: np.ndarray, max_dim: int | None) -> np.ndarray:
    if max_dim is None or max_dim <= 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    return cv2.resize(
        img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )


def _measure_image(
    img: np.ndarray,
    clean_img: np.ndarray | None,
    gt_text: str | None,
    ocr_enabled: bool,
    lang: str,
    psm: int,
    lowercase_cer: bool,
) -> tuple[float | None, float | None, float | None, str]:
    psnr_val: float | None = None
    ssim_val: float | None = None
    if clean_img is not None and clean_img.shape == img.shape:
        psnr_val = compute_psnr(clean_img, img)
        ssim_val = compute_ssim(clean_img, img)

    cer_val: float | None = None
    ocr_text = ""
    if ocr_enabled and gt_text:
        ocr_text = run_ocr(img, lang=lang, psm=psm)
        cer_val = compute_cer(gt_text, ocr_text, lowercase=lowercase_cer)

    return psnr_val, ssim_val, cer_val, ocr_text


def _metric_subtitle(
    psnr_val: float | None,
    ssim_val: float | None,
    cer_val: float | None,
) -> str:
    parts = []
    if psnr_val is not None:
        parts.append(f"PSNR:{psnr_val:.2f}")
    if ssim_val is not None:
        parts.append(f"SSIM:{ssim_val:.3f}")
    if cer_val is not None:
        parts.append(f"CER:{cer_val * 100:.1f}%")
    return " | ".join(parts)


def evaluate_sample(
    sample: DatasetSample,
    order: list[str],
    state: dict[str, StageState],
    lang: str = "eng",
    psm: int = 6,
    lowercase_cer: bool = False,
    skip_ocr: bool = False,
    include_visuals: bool = True,
    max_dim: int | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> EvaluationResult:
    """Jalankan evaluasi PSNR, SSIM, dan CER untuk Input Asli, Baseline GHE, dan Pipeline Sidebar."""
    degraded = _resize_max_dim(sample.degraded, max_dim)
    clean_img = (
        _resize_max_dim(sample.clean, max_dim) if sample.clean is not None else None
    )
    gt_text = sample.gt_text.strip() if sample.gt_text else None
    ocr_enabled = not skip_ocr and bool(gt_text) and is_tesseract_available()
    pipeline_label = format_pipeline_label(order, state)
    total_steps = 3

    if on_progress is not None:
        on_progress(0, total_steps, "Mengevaluasi Input Asli (Tanpa Pipeline)...")

    raw_psnr, raw_ssim, raw_cer, raw_ocr = _measure_image(
        degraded, clean_img, gt_text, ocr_enabled, lang, psm, lowercase_cer
    )
    raw_row: dict[str, object] = {
        "image": sample.name,
        "pipeline": "Tanpa Pipeline (Input Asli)",
        "psnr": raw_psnr,
        "ssim": raw_ssim,
        "cer": raw_cer,
        "runtime_ms": 0.0,
        "ocr_preview": raw_ocr[:120].replace("\n", " "),
    }

    if on_progress is not None:
        on_progress(
            1,
            total_steps,
            "Mengevaluasi Baseline Klasik (Global Histogram Equalization / GHE)...",
        )

    t0 = time.perf_counter()
    baseline_img = global_equalize(degraded)
    baseline_ms = (time.perf_counter() - t0) * 1000.0
    base_psnr, base_ssim, base_cer, base_ocr = _measure_image(
        baseline_img, clean_img, gt_text, ocr_enabled, lang, psm, lowercase_cer
    )
    baseline_row: dict[str, object] = {
        "image": sample.name,
        "pipeline": "Baseline Klasik: Global Histogram Equalization (GHE)",
        "psnr": base_psnr,
        "ssim": base_ssim,
        "cer": base_cer,
        "runtime_ms": round(baseline_ms, 2),
        "ocr_preview": base_ocr[:120].replace("\n", " "),
    }

    if on_progress is not None:
        on_progress(2, total_steps, f"Mengevaluasi pipeline ({pipeline_label})...")

    processed, elapsed_ms = _run_custom_pipeline(degraded, order, state)
    pipe_psnr, pipe_ssim, pipe_cer, pipe_ocr = _measure_image(
        processed, clean_img, gt_text, ocr_enabled, lang, psm, lowercase_cer
    )
    pipe_row: dict[str, object] = {
        "image": sample.name,
        "pipeline": pipeline_label,
        "psnr": pipe_psnr,
        "ssim": pipe_ssim,
        "cer": pipe_cer,
        "runtime_ms": round(elapsed_ms, 2),
        "ocr_preview": pipe_ocr[:120].replace("\n", " "),
    }

    rows = [raw_row, baseline_row, pipe_row]

    visual_name: str | None = None
    visual_png: bytes | None = None
    if include_visuals:
        visual_panels: list[tuple[str, str, np.ndarray]] = [
            ("Input Asli", _metric_subtitle(raw_psnr, raw_ssim, raw_cer), degraded),
            (
                "Baseline (GHE)",
                _metric_subtitle(base_psnr, base_ssim, base_cer),
                baseline_img,
            ),
            (
                "Hasil Pipeline",
                _metric_subtitle(pipe_psnr, pipe_ssim, pipe_cer),
                processed,
            ),
        ]
        if clean_img is not None:
            visual_panels.append(("Referensi (Clean GT)", "Ground Truth", clean_img))

        stem = Path(sample.name).stem
        visual_name = f"{stem}_comparison.png"
        visual_png = render_comparison_png(visual_panels)

    if on_progress is not None:
        on_progress(total_steps, total_steps, "Evaluasi selesai!")

    return EvaluationResult(
        image_name=sample.name,
        pipeline_label=pipeline_label,
        rows=rows,
        csv_text=rows_to_csv_text(rows),
        visual_name=visual_name,
        visual_png=visual_png,
    )
