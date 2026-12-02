import math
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
    build_markdown_report,
    render_comparison_png,
    rows_to_csv_text,
)
from visioner.pipeline import DEFAULT_ORDER, STAGES, StageState
from visioner.utils.baseline import global_equalize


@dataclass(frozen=True)
class DatasetSample:
    name: str
    degraded: np.ndarray
    clean: np.ndarray | None = None
    gt_text: str | None = None


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    stages: tuple[str, ...] | None = None
    fn: Callable[[np.ndarray], np.ndarray] | None = None


@dataclass(frozen=True)
class EvaluationResult:
    per_image_rows: list[dict[str, object]]
    summary_csv: str
    per_image_csv: str
    report_md: str
    visuals: dict[str, bytes]


def build_scenarios() -> list[Scenario]:
    """Daftar lengkap skenario: Input Asli, Baseline GHE, Full Pipeline, dan Ablasi."""
    return [
        Scenario("raw", "Input Asli (Tanpa Proses)", stages=()),
        Scenario(
            "baseline_ghe",
            "Baseline: Global Histogram Equalization (GHE)",
            fn=global_equalize,
        ),
        Scenario(
            "full_pipeline",
            "Full Pipeline (Gamma -> Denoise -> CLAHE -> Sharpen)",
            stages=tuple(DEFAULT_ORDER),
        ),
        Scenario(
            "ablation_no_gamma",
            "Ablasi: Tanpa Gamma",
            stages=tuple(k for k in DEFAULT_ORDER if k != "gamma"),
        ),
        Scenario(
            "ablation_no_denoise",
            "Ablasi: Tanpa Denoise (NLM)",
            stages=tuple(k for k in DEFAULT_ORDER if k != "denoise"),
        ),
        Scenario(
            "ablation_no_equalize",
            "Ablasi: Tanpa CLAHE",
            stages=tuple(k for k in DEFAULT_ORDER if k != "equalize"),
        ),
        Scenario(
            "ablation_no_sharpen",
            "Ablasi: Tanpa Sharpen",
            stages=tuple(k for k in DEFAULT_ORDER if k != "sharpen"),
        ),
        Scenario(
            "ablation_clahe_before_denoise",
            "Ablasi Urutan: CLAHE sebelum Denoise",
            stages=("gamma", "equalize", "denoise", "sharpen"),
        ),
    ]


def _run_scenario_cached(
    img: np.ndarray,
    scenario: Scenario,
    stage_cache: dict[tuple[str, ...], tuple[np.ndarray, float]],
    state: dict[str, StageState],
) -> tuple[np.ndarray, float]:
    """Jalankan skenario dengan cache prefix tahap agar denoise tidak dihitung ulang."""
    if scenario.fn is not None:
        t0 = time.perf_counter()
        out = scenario.fn(img)
        return out, (time.perf_counter() - t0) * 1000.0

    stages = scenario.stages or ()
    if not stages:
        return img.copy(), 0.0

    prefix: list[str] = []
    current = img
    total_ms = 0.0
    for key in stages:
        prefix.append(key)
        cache_key = tuple(prefix)
        if cache_key in stage_cache:
            current, step_ms = stage_cache[cache_key]
        else:
            t0 = time.perf_counter()
            current = STAGES[key]["fn"](current, *state[key]["args"])
            step_ms = (time.perf_counter() - t0) * 1000.0
            stage_cache[cache_key] = (current, step_ms)
        total_ms += step_ms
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


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None, None
    arr = np.asarray(finite, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def evaluate_samples(
    samples: list[DatasetSample],
    state: dict[str, StageState],
    lang: str = "eng",
    psm: int = 6,
    lowercase_cer: bool = False,
    skip_ocr: bool = False,
    include_visuals: bool = True,
    max_dim: int | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> EvaluationResult:
    """Jalankan evaluasi PSNR, SSIM, dan CER sepenuhnya di RAM (tanpa menulis disk)."""
    if not samples:
        raise ValueError("Daftar sampel uji kosong.")

    has_any_gt = any(s.gt_text for s in samples)
    ocr_enabled = not skip_ocr and has_any_gt and is_tesseract_available()

    scenarios = build_scenarios()

    per_image_rows: list[dict[str, object]] = []
    visuals: dict[str, bytes] = {}
    total_steps = len(samples) * len(scenarios)
    done_steps = 0

    for sample in samples:
        degraded = _resize_max_dim(sample.degraded, max_dim)
        clean_img = (
            _resize_max_dim(sample.clean, max_dim) if sample.clean is not None else None
        )
        gt_text = sample.gt_text.strip() if sample.gt_text else None

        stage_cache: dict[tuple[str, ...], tuple[np.ndarray, float]] = {}
        visual_panels: list[tuple[str, str, np.ndarray]] = []

        for sc in scenarios:
            if on_progress is not None:
                on_progress(done_steps, total_steps, f"{sample.name} — {sc.label}")

            processed, elapsed_ms = _run_scenario_cached(
                degraded, sc, stage_cache, state
            )

            psnr_val: float | None = None
            ssim_val: float | None = None
            if clean_img is not None and clean_img.shape == processed.shape:
                psnr_val = compute_psnr(clean_img, processed)
                ssim_val = compute_ssim(clean_img, processed)

            cer_val: float | None = None
            ocr_text = ""
            if ocr_enabled and gt_text:
                ocr_text = run_ocr(processed, lang=lang, psm=psm)
                cer_val = compute_cer(gt_text, ocr_text, lowercase=lowercase_cer)

            done_steps += 1
            if on_progress is not None:
                on_progress(done_steps, total_steps, f"{sample.name} — {sc.label}")

            per_image_rows.append(
                {
                    "image": sample.name,
                    "scenario": sc.key,
                    "label": sc.label,
                    "psnr": psnr_val,
                    "ssim": ssim_val,
                    "cer": cer_val,
                    "runtime_ms": round(elapsed_ms, 2),
                    "ocr_preview": ocr_text[:120].replace("\n", " "),
                }
            )

            if include_visuals and sc.key in {"raw", "baseline_ghe", "full_pipeline"}:
                parts = []
                if psnr_val is not None:
                    parts.append(f"PSNR:{psnr_val:.2f}")
                if ssim_val is not None:
                    parts.append(f"SSIM:{ssim_val:.3f}")
                if cer_val is not None:
                    parts.append(f"CER:{cer_val * 100:.1f}%")
                short_title = {
                    "raw": "Input Asli",
                    "baseline_ghe": "Baseline (GHE)",
                    "full_pipeline": "Full Pipeline",
                }[sc.key]
                visual_panels.append((short_title, " | ".join(parts), processed))

        if include_visuals and visual_panels:
            if clean_img is not None:
                visual_panels.append(("Referensi (Clean GT)", "Ground Truth", clean_img))
            stem = Path(sample.name).stem
            visuals[f"{stem}_comparison.png"] = render_comparison_png(visual_panels)

    summary_rows: list[dict[str, object]] = []
    by_scenario: dict[str, list[dict[str, object]]] = {s.key: [] for s in scenarios}
    for row in per_image_rows:
        by_scenario[str(row["scenario"])].append(row)

    for sc in scenarios:
        rows = by_scenario[sc.key]
        psnr_mean, psnr_std = _mean_std(
            [float(r["psnr"]) for r in rows if r["psnr"] is not None]
        )
        ssim_mean, ssim_std = _mean_std(
            [float(r["ssim"]) for r in rows if r["ssim"] is not None]
        )
        cer_mean, cer_std = _mean_std(
            [float(r["cer"]) for r in rows if r["cer"] is not None]
        )
        rt_mean, _ = _mean_std([float(r["runtime_ms"]) for r in rows])

        summary_rows.append(
            {
                "scenario": sc.key,
                "label": sc.label,
                "n_images": len(rows),
                "psnr_mean": psnr_mean,
                "psnr_std": psnr_std,
                "ssim_mean": ssim_mean,
                "ssim_std": ssim_std,
                "cer_mean": cer_mean,
                "cer_std": cer_std,
                "runtime_ms_mean": rt_mean,
            }
        )

    ghe_row = next(r for r in summary_rows if r["scenario"] == "baseline_ghe")
    for row in summary_rows:
        row["delta_psnr_vs_ghe"] = (
            float(row["psnr_mean"]) - float(ghe_row["psnr_mean"])
            if row["psnr_mean"] is not None and ghe_row["psnr_mean"] is not None
            else None
        )
        row["delta_ssim_vs_ghe"] = (
            float(row["ssim_mean"]) - float(ghe_row["ssim_mean"])
            if row["ssim_mean"] is not None and ghe_row["ssim_mean"] is not None
            else None
        )
        row["delta_cer_vs_ghe"] = (
            float(row["cer_mean"]) - float(ghe_row["cer_mean"])
            if row["cer_mean"] is not None and ghe_row["cer_mean"] is not None
            else None
        )

    return EvaluationResult(
        per_image_rows=per_image_rows,
        summary_csv=rows_to_csv_text(summary_rows),
        per_image_csv=rows_to_csv_text(per_image_rows),
        report_md=build_markdown_report(summary_rows, per_image_rows),
        visuals=visuals,
    )
