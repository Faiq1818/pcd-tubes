import io
import zipfile
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import streamlit as st

from visioner.evaluation.degrade import (
    PRESETS,
    DegradePreset,
    degrade_image,
)
from visioner.evaluation.metrics import is_tesseract_available
from visioner.evaluation.runner import (
    DatasetSample,
    EvaluationResult,
    evaluate_samples,
)
from visioner.pipeline import StageState
from visioner.ui import show


def _decode_image_bytes(raw: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Gagal mengenkode gambar ke PNG.")
    return buf.tobytes()


def _pack_results_zip(result: EvaluationResult) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.csv", result.summary_csv)
        zf.writestr("per_image.csv", result.per_image_csv)
        zf.writestr("report.md", result.report_md)
        for fname, png_bytes in result.visuals.items():
            zf.writestr(f"visuals/{fname}", png_bytes)
    return buf.getvalue()


def _pack_samples_zip(samples: list[DatasetSample]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for s in samples:
            stem = Path(s.name).stem
            zf.writestr(f"degraded/{stem}.png", _encode_png(s.degraded))
            if s.clean is not None:
                zf.writestr(f"clean/{stem}.png", _encode_png(s.clean))
            if s.gt_text:
                zf.writestr(f"ground_truth/{stem}.txt", s.gt_text)
    return buf.getvalue()


def _match_files[T](
    primary_names: list[str],
    secondary: list[tuple[str, T]],
) -> tuple[list[tuple[str, T] | None], bool]:
    """Pasangkan file sekunder ke file utama berdasarkan nama (stem),
    lalu fallback berdasarkan urutan jika jumlah sisa sama.
    """
    matched: list[tuple[str, T] | None] = [None] * len(primary_names)
    by_stem: dict[str, int] = {
        Path(name).stem: idx for idx, (name, _) in enumerate(secondary)
    }
    used_secondary: set[int] = set()

    for i, pname in enumerate(primary_names):
        sec_idx = by_stem.get(Path(pname).stem)
        if sec_idx is not None and sec_idx not in used_secondary:
            matched[i] = secondary[sec_idx]
            used_secondary.add(sec_idx)

    unmatched_primary = [i for i, m in enumerate(matched) if m is None]
    unused_secondary = [
        j for j in range(len(secondary)) if j not in used_secondary
    ]

    if unmatched_primary and len(unmatched_primary) == len(unused_secondary):
        for i, j in zip(unmatched_primary, unused_secondary, strict=True):
            matched[i] = secondary[j]
        return matched, False

    has_unmatched_secondary = bool(unused_secondary)
    return matched, has_unmatched_secondary


def render_batch_evaluation_tab(state: dict[str, StageState]) -> None:
    """Tab Streamlit evaluasi batch & studi ablasi sepenuhnya di RAM."""
    st.subheader("Evaluasi Dataset & Studi Ablasi (PSNR, SSIM, CER vs Baseline GHE)")
    st.caption(
        "Seluruh proses berjalan di RAM menggunakan parameter slider di sidebar tanpa "
        "membuat folder/file otomatis di disk. Unduh CSV, laporan Markdown, atau ZIP "
        "hanya jika diperlukan."
    )

    ram_samples: list[DatasetSample] = st.session_state.get("ram_samples", [])
    source_options = ["Upload file dari komputer"]
    if ram_samples:
        source_options.insert(
            0, f"Gunakan dataset dari tab Generator Degradasi ({len(ram_samples)} gambar)"
        )

    source_mode = (
        st.radio("Sumber dataset uji", source_options, horizontal=True)
        if len(source_options) > 1
        else source_options[0]
    )

    samples_to_eval: list[DatasetSample] = []

    if source_mode.startswith("Gunakan dataset dari tab Generator"):
        samples_to_eval = ram_samples
        st.info(
            f"Siap mengevaluasi {len(samples_to_eval)} gambar dari RAM "
            "(termasuk pasangan referensi bersih & teks ground truth jika tersedia)."
        )
    else:
        u1, u2, u3 = st.columns(3)
        with u1:
            deg_files = st.file_uploader(
                "Gambar uji / degraded (wajib)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
                key="batch_deg_upload",
            )
        with u2:
            clean_files = st.file_uploader(
                "Referensi bersih (opsional, untuk PSNR & SSIM)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
                key="batch_clean_upload",
            )
        with u3:
            gt_files = st.file_uploader(
                "Teks ground truth .txt (opsional, untuk CER OCR)",
                type=["txt"],
                accept_multiple_files=True,
                key="batch_gt_upload",
            )

        decoded_deg: list[tuple[str, np.ndarray]] = []
        for f in deg_files or []:
            img_deg = _decode_image_bytes(f.getvalue())
            if img_deg is not None:
                decoded_deg.append((f.name, img_deg))

        decoded_clean: list[tuple[str, np.ndarray]] = []
        for f in clean_files or []:
            img_c = _decode_image_bytes(f.getvalue())
            if img_c is not None:
                decoded_clean.append((f.name, img_c))

        decoded_gt: list[tuple[str, str]] = [
            (f.name, f.getvalue().decode("utf-8", errors="replace"))
            for f in (gt_files or [])
        ]

        deg_names = [name for name, _ in decoded_deg]
        matched_clean, clean_mismatch = _match_files(deg_names, decoded_clean)
        matched_gt, gt_mismatch = _match_files(deg_names, decoded_gt)

        pair_preview: list[dict[str, str]] = []
        size_warnings: list[str] = []

        for (deg_name, img_deg), clean_pair, gt_pair in zip(
            decoded_deg, matched_clean, matched_gt, strict=True
        ):
            clean_name = clean_pair[0] if clean_pair is not None else "-"
            clean_img = clean_pair[1] if clean_pair is not None else None
            gt_name = gt_pair[0] if gt_pair is not None else "-"
            gt_txt = gt_pair[1] if gt_pair is not None else None

            if clean_img is not None and clean_img.shape != img_deg.shape:
                size_warnings.append(
                    f"`{deg_name}` ({img_deg.shape[1]}x{img_deg.shape[0]}) vs "
                    f"`{clean_name}` ({clean_img.shape[1]}x{clean_img.shape[0]})"
                )

            samples_to_eval.append(
                DatasetSample(
                    name=deg_name,
                    degraded=img_deg,
                    clean=clean_img,
                    gt_text=gt_txt,
                )
            )
            pair_preview.append(
                {
                    "Gambar Uji": deg_name,
                    "Referensi Bersih": clean_name,
                    "Ground Truth (.txt)": gt_name,
                }
            )

        if pair_preview:
            with st.expander(f"Pasangan file yang terdeteksi ({len(pair_preview)})"):
                st.table(pair_preview)
        if clean_mismatch:
            st.warning(
                "Sebagian file referensi bersih tidak dapat dipasangkan karena "
                "nama file dan jumlah file tidak sama dengan gambar uji."
            )
        if gt_mismatch:
            st.warning(
                "Sebagian file `.txt` tidak dapat dipasangkan karena "
                "nama file dan jumlah file tidak sama dengan gambar uji."
            )
        if size_warnings:
            st.warning(
                "Ukuran piksel berbeda (PSNR & SSIM dilewati untuk pasangan ini): "
                + ", ".join(size_warnings)
            )

    opt1, opt2 = st.columns(2)
    with opt1:
        batch_lang = st.text_input(
            "Bahasa Tesseract OCR", value="eng", key="batch_ocr_lang"
        )
        batch_psm = st.number_input("Tesseract PSM", min_value=1, max_value=13, value=6)
        max_dim_opt = st.number_input(
            "Batas sisi terpanjang gambar (0 = resolusi asli)",
            min_value=0,
            max_value=4000,
            value=0,
            step=200,
        )
    with opt2:
        batch_lowercase = st.checkbox(
            "Abai huruf besar/kecil saat hitung CER", value=False
        )
        skip_ocr = st.checkbox("Lewati OCR (hanya hitung PSNR & SSIM)", value=False)
        include_visuals = st.checkbox(
            "Buat pratinjau perbandingan side-by-side", value=True
        )

    if not skip_ocr and not is_tesseract_available():
        st.info(
            "Tesseract OCR belum terdeteksi di PATH sistem. Evaluasi tetap berjalan "
            "untuk PSNR & SSIM; pasang Tesseract (mis. `nix-shell -p tesseract`) "
            "untuk mengaktifkan CER OCR."
        )

    if st.button(
        "Jalankan Evaluasi & Ablasi",
        type="primary",
        disabled=not samples_to_eval,
    ):
        progress_bar = st.progress(0.0, text="Memulai evaluasi...")

        def _update_progress(done: int, total: int, msg: str) -> None:
            ratio = done / total if total > 0 else 1.0
            progress_bar.progress(
                min(max(ratio, 0.0), 1.0), text=f"({done}/{total}) {msg}"
            )

        try:
            eval_result = evaluate_samples(
                samples=samples_to_eval,
                state=state,
                lang=batch_lang,
                psm=int(batch_psm),
                lowercase_cer=batch_lowercase,
                skip_ocr=skip_ocr,
                include_visuals=include_visuals,
                max_dim=int(max_dim_opt) if max_dim_opt > 0 else None,
                on_progress=_update_progress,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Evaluasi gagal: {exc}")
        else:
            progress_bar.progress(1.0, text="Evaluasi selesai!")
            st.session_state["eval_result"] = eval_result

    result = cast(EvaluationResult | None, st.session_state.get("eval_result"))
    if result is not None:
        st.markdown(result.report_md)

        dl_cols = st.columns(4)
        with dl_cols[0]:
            st.download_button(
                "Download summary.csv",
                result.summary_csv.encode("utf-8"),
                file_name="summary.csv",
                mime="text/csv",
                key="dl_summary_csv",
            )
        with dl_cols[1]:
            st.download_button(
                "Download per_image.csv",
                result.per_image_csv.encode("utf-8"),
                file_name="per_image.csv",
                mime="text/csv",
                key="dl_per_image_csv",
            )
        with dl_cols[2]:
            st.download_button(
                "Download report.md",
                result.report_md.encode("utf-8"),
                file_name="report.md",
                mime="text/markdown",
                key="dl_report_md",
            )
        with dl_cols[3]:
            st.download_button(
                "Download semua (.zip)",
                _pack_results_zip(result),
                file_name="evaluation_results.zip",
                mime="application/zip",
                key="dl_all_zip",
            )

        with st.expander("Detail hasil per gambar"):
            st.dataframe(result.per_image_rows, width="stretch")

        if result.visuals:
            with st.expander(f"Pratinjau perbandingan visual ({len(result.visuals)})"):
                selected_name = st.selectbox(
                    "Pilih gambar perbandingan",
                    list(result.visuals.keys()),
                )
                if selected_name is not None:
                    png_bytes = result.visuals[selected_name]
                    st.image(png_bytes, width="stretch")
                    st.download_button(
                        f"Download {selected_name}",
                        png_bytes,
                        file_name=selected_name,
                        mime="image/png",
                        key=f"dl_vis_{selected_name}",
                    )


def render_degradation_tab() -> None:
    """Tab Streamlit generator dataset terdegradasi (pixel-aligned) di RAM."""
    st.subheader("Generator Dataset Terdegradasi (Pixel-Aligned, di RAM)")
    st.caption(
        "Upload foto dokumen bersih Anda untuk menghasilkan versi gelap/buram/noise "
        "di RAM. Hasil langsung bisa dikirim ke tab Evaluasi & Ablasi atau diunduh "
        "sebagai ZIP bila diperlukan."
    )

    u1, u2 = st.columns(2)
    with u1:
        clean_uploads = st.file_uploader(
            "Upload foto dokumen bersih (bisa pilih banyak)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
            key="deg_clean_uploads",
        )
        gt_uploads = st.file_uploader(
            "Upload teks ground truth .txt (opsional)",
            type=["txt"],
            accept_multiple_files=True,
            key="deg_gt_uploads",
        )
    with u2:
        preset_choice = cast(
            DegradePreset,
            st.selectbox("Preset degradasi", list(PRESETS.keys()), index=3),
        )
        seed_val = int(
            st.number_input("Random seed (reproducible)", min_value=0, value=42, step=1)
        )

    if st.button(
        "Degradasi Foto yang Diupload (di RAM)",
        type="primary",
        disabled=not clean_uploads,
    ):
        decoded_clean: list[tuple[str, np.ndarray]] = []
        for f in clean_uploads or []:
            clean_img = _decode_image_bytes(f.getvalue())
            if clean_img is not None:
                decoded_clean.append((f.name, clean_img))

        decoded_gt: list[tuple[str, str]] = [
            (f.name, f.getvalue().decode("utf-8", errors="replace"))
            for f in (gt_uploads or [])
        ]
        matched_gt, _ = _match_files(
            [name for name, _ in decoded_clean], decoded_gt
        )

        generated = [
            DatasetSample(
                name=fname,
                degraded=degrade_image(
                    clean_img, preset=preset_choice, seed=seed_val + idx
                ),
                clean=clean_img,
                gt_text=gt_pair[1] if gt_pair is not None else None,
            )
            for idx, ((fname, clean_img), gt_pair) in enumerate(
                zip(decoded_clean, matched_gt, strict=True)
            )
        ]
        st.session_state["ram_samples"] = generated
        st.success(
            f"Berhasil mendegradasi {len(generated)} foto ({preset_choice}) di RAM. "
            "Buka tab 'Evaluasi & Ablasi' untuk langsung mengujinya."
        )

    ram_samples: list[DatasetSample] = st.session_state.get("ram_samples", [])
    if ram_samples:
        st.download_button(
            f"Download dataset hasil degradasi ({len(ram_samples)} gambar, .zip)",
            _pack_samples_zip(ram_samples),
            file_name=f"dataset_{preset_choice}.zip",
            mime="application/zip",
            key="dl_degraded_zip",
        )
        selected_idx = st.selectbox(
            "Pratinjau gambar di RAM",
            range(len(ram_samples)),
            format_func=lambda i: ram_samples[i].name,
        )
        sample = ram_samples[selected_idx]
        p1, p2 = st.columns(2)
        with p1:
            if sample.clean is not None:
                show(f"Bersih ({sample.name})", sample.clean)
        with p2:
            show(f"Terdegradasi ({sample.name})", sample.degraded)
