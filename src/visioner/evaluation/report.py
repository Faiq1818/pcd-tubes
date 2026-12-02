import csv
import io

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
