import csv
import io
import math

import cv2
import numpy as np


def _label_tile(img: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    header_h = 54 if subtitle else 34
    canvas = np.full(
        (bgr.shape[0] + header_h, bgr.shape[1], 3), 245, dtype=np.uint8
    )
    canvas[header_h:, :, :] = bgr
    cv2.putText(
        canvas,
        title,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            canvas,
            subtitle,
            (10, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (60, 60, 60),
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_comparison_png(panels: list[tuple[str, str, np.ndarray]]) -> bytes:
    """Bangun gambar perbandingan side-by-side sebagai bytes PNG di RAM."""
    tiles = [_label_tile(img, title, sub) for title, sub, img in panels]
    max_h = max(t.shape[0] for t in tiles)
    padded = []
    for t in tiles:
        if t.shape[0] < max_h:
            pad = np.full((max_h - t.shape[0], t.shape[1], 3), 245, dtype=np.uint8)
            t = np.vstack([t, pad])
        padded.append(t)
    sep = np.full((max_h, 6, 3), 200, dtype=np.uint8)
    row_parts: list[np.ndarray] = []
    for idx, tile in enumerate(padded):
        if idx > 0:
            row_parts.append(sep)
        row_parts.append(tile)
    combined = np.hstack(row_parts)
    ok, buf = cv2.imencode(".png", combined)
    if not ok:
        raise RuntimeError("Gagal mengonversi gambar perbandingan ke PNG.")
    return buf.tobytes()


def rows_to_csv_text(rows: list[dict[str, object]]) -> str:
    """Serialisasi daftar baris dict menjadi string CSV di RAM."""
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for row in rows:
        cleaned = {
            k: ("" if v is None else f"{v:.6f}" if isinstance(v, float) else v)
            for k, v in row.items()
        }
        writer.writerow(cleaned)
    return buf.getvalue()


def _fmt_metric(mean: float | None, std: float | None, decimals: int = 2) -> str:
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _fmt_delta(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}{suffix}"


def build_markdown_report(
    summary_rows: list[dict[str, object]],
    per_image_rows: list[dict[str, object]],
) -> str:
    """Bangun laporan Markdown ringkasan evaluasi, ablasi, dan kasus gagal di RAM."""
    lines: list[str] = [
        "# Laporan Evaluasi & Studi Ablasi",
        "",
        "Perbandingan kualitas peningkatan foto dokumen menggunakan metrik **PSNR (dB, lebih tinggi lebih baik)**, **SSIM (lebih tinggi lebih baik)**, dan **CER OCR (%, lebih rendah lebih baik)** terhadap baseline **Global Histogram Equalization (GHE)**.",
        "",
        "## Ringkasan Hasil (Rata-rata ± Std)",
        "",
        "| Skenario | N | PSNR (dB) ↑ | ΔPSNR vs GHE | SSIM ↑ | ΔSSIM vs GHE | CER (%) ↓ | ΔCER vs GHE | Waktu (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in summary_rows:
        psnr_str = _fmt_metric(row["psnr_mean"], row["psnr_std"], 2)  # type: ignore[arg-type]
        ssim_str = _fmt_metric(row["ssim_mean"], row["ssim_std"], 4)  # type: ignore[arg-type]
        cer_mean = (
            float(row["cer_mean"]) * 100.0 if row["cer_mean"] is not None else None
        )
        cer_std = float(row["cer_std"]) * 100.0 if row["cer_std"] is not None else None
        cer_str = _fmt_metric(cer_mean, cer_std, 2)

        d_psnr = _fmt_delta(row["delta_psnr_vs_ghe"], 2)  # type: ignore[arg-type]
        d_ssim = _fmt_delta(row["delta_ssim_vs_ghe"], 4)  # type: ignore[arg-type]
        d_cer_raw = row["delta_cer_vs_ghe"]
        d_cer = _fmt_delta(
            float(d_cer_raw) * 100.0 if d_cer_raw is not None else None, 2, "%"
        )
        rt_str = (
            f"{float(row['runtime_ms_mean']):.1f}"
            if row["runtime_ms_mean"] is not None
            else "-"
        )
        lines.append(
            f"| {row['label']} | {row['n_images']} | {psnr_str} | {d_psnr} | "
            f"{ssim_str} | {d_ssim} | {cer_str} | {d_cer} | {rt_str} |"
        )

    full_rows = [r for r in per_image_rows if r["scenario"] == "full_pipeline"]
    if full_rows:
        lines.extend(["", "## Kandidat Kasus Gagal (Failure Cases — Full Pipeline)", ""])
        has_cer = any(r["cer"] is not None for r in full_rows)
        has_psnr = any(r["psnr"] is not None for r in full_rows)

        if has_cer:
            worst = sorted(
                (r for r in full_rows if r["cer"] is not None),
                key=lambda r: float(r["cer"]),
                reverse=True,
            )[:3]
            lines.append("**CER tertinggi (keterbacaan OCR terburuk):**")
            for r in worst:
                psnr_t = f"{float(r['psnr']):.2f} dB" if r["psnr"] is not None else "-"
                ssim_t = f"{float(r['ssim']):.4f}" if r["ssim"] is not None else "-"
                lines.append(
                    f"- `{r['image']}` — CER: **{float(r['cer']) * 100:.2f}%**, "
                    f"PSNR: {psnr_t}, SSIM: {ssim_t}"
                )
        elif has_psnr:
            worst = sorted(
                (r for r in full_rows if r["psnr"] is not None),
                key=lambda r: float(r["psnr"]),
            )[:3]
            lines.append("**PSNR terendah:**")
            for r in worst:
                ssim_t = f"{float(r['ssim']):.4f}" if r["ssim"] is not None else "-"
                lines.append(
                    f"- `{r['image']}` — PSNR: **{float(r['psnr']):.2f} dB**, "
                    f"SSIM: {ssim_t}"
                )

    lines.append("")
    return "\n".join(lines)
