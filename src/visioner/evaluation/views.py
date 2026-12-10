import io
import math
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
    evaluate_sample,
    format_pipeline_label,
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
        zf.writestr("hasil_evaluasi.csv", result.csv_text)
        if result.visual_name and result.visual_png is not None:
            zf.writestr(result.visual_name, result.visual_png)
    return buf.getvalue()


def _pack_sample_zip(sample: DatasetSample) -> bytes:
    buf = io.BytesIO()
    stem = Path(sample.name).stem
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"degraded/{stem}.png", _encode_png(sample.degraded))
        if sample.clean is not None:
            zf.writestr(f"clean/{stem}.png", _encode_png(sample.clean))
        if sample.gt_text:
            zf.writestr(f"ground_truth/{stem}.txt", sample.gt_text)
    return buf.getvalue()


def _format_display_row(row: dict[str, object]) -> dict[str, object]:
    psnr_raw = cast(float | None, row["psnr"])
    ssim_raw = cast(float | None, row["ssim"])
    cer_raw = cast(float | None, row["cer"])
    rt_raw = cast(float, row["runtime_ms"])

    psnr_val = (
        round(psnr_raw, 2)
        if psnr_raw is not None and math.isfinite(psnr_raw)
        else psnr_raw
    )
    ssim_val = (
        round(ssim_raw, 4)
        if ssim_raw is not None and math.isfinite(ssim_raw)
        else ssim_raw
    )
    cer_pct = (
        round(cer_raw * 100.0, 2)
        if cer_raw is not None and math.isfinite(cer_raw)
        else cer_raw
    )

    return {
        "Pipeline": row["pipeline"],
        "PSNR (dB)": psnr_val,
        "SSIM": ssim_val,
        "CER (%)": cer_pct,
        "Waktu (ms)": round(rt_raw, 2),
        "Pratinjau OCR": row["ocr_preview"],
    }


def render_evaluation_tab(order: list[str], state: dict[str, StageState]) -> None:
    """Tab Streamlit evaluasi untuk 1 gambar sesuai pipeline yang dipilih di sidebar."""
    st.subheader("Evaluasi Pipeline (PSNR, SSIM, CER)")
    active_pipeline = format_pipeline_label(order, state)
    st.caption(
        f"Pipeline aktif dari sidebar: **{active_pipeline}** "
        "(mengikuti urutan, checkbox, dan slider di sidebar kiri; dibandingkan dengan "
        "**Input Asli** dan **Baseline Klasik: Global Histogram Equalization / GHE**)."
    )

    ram_sample = cast(DatasetSample | None, st.session_state.get("ram_sample"))
    source_options = ["Upload file dari komputer"]
    if ram_sample is not None:
        source_options.insert(
            0, f"Gunakan gambar dari tab Generator Degradasi ({ram_sample.name})"
        )

    source_mode = (
        st.radio("Sumber gambar uji", source_options, horizontal=True)
        if len(source_options) > 1
        else source_options[0]
    )

    sample_to_eval: DatasetSample | None = None

    if ram_sample is not None and source_mode.startswith(
        "Gunakan gambar dari tab Generator"
    ):
        sample_to_eval = ram_sample
        st.info(
            f"Siap mengevaluasi `{ram_sample.name}` dari RAM "
            "(termasuk referensi bersih & teks ground truth jika tersedia)."
        )
    else:
        u1, u2, u3 = st.columns(3)
        with u1:
            deg_file = st.file_uploader(
                "Gambar uji / degraded (wajib, 1 gambar)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=False,
                key="eval_deg_upload",
            )
        with u2:
            clean_file = st.file_uploader(
                "Referensi bersih (opsional, untuk PSNR & SSIM)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=False,
                key="eval_clean_upload",
            )
        with u3:
            gt_file = st.file_uploader(
                "Teks ground truth .txt (opsional, untuk CER OCR)",
                type=["txt"],
                accept_multiple_files=False,
                key="eval_gt_upload",
            )

        img_deg = _decode_image_bytes(deg_file.getvalue()) if deg_file else None
        img_clean = _decode_image_bytes(clean_file.getvalue()) if clean_file else None
        gt_txt = (
            gt_file.getvalue().decode("utf-8", errors="replace") if gt_file else None
        )

        if deg_file is not None and img_deg is None:
            st.error("Gagal membaca gambar uji.")
        if clean_file is not None and img_clean is None:
            st.error("Gagal membaca gambar referensi bersih.")

        if img_deg is not None and deg_file is not None:
            if (
                img_clean is not None
                and clean_file is not None
                and img_clean.shape != img_deg.shape
            ):
                st.warning(
                    "Ukuran piksel berbeda (PSNR & SSIM dilewati): "
                    f"`{deg_file.name}` ({img_deg.shape[1]}x{img_deg.shape[0]}) vs "
                    f"`{clean_file.name}` ({img_clean.shape[1]}x{img_clean.shape[0]})"
                )

            sample_to_eval = DatasetSample(
                name=deg_file.name,
                degraded=img_deg,
                clean=img_clean,
                gt_text=gt_txt,
            )

    opt1, opt2 = st.columns(2)
    with opt1:
        ocr_lang = st.text_input(
            "Bahasa Tesseract OCR", value="eng", key="eval_ocr_lang"
        )
        ocr_psm = st.number_input("Tesseract PSM", min_value=1, max_value=13, value=6)
        max_dim_opt = st.number_input(
            "Batas sisi terpanjang gambar (0 = resolusi asli)",
            min_value=0,
            max_value=4000,
            value=0,
            step=200,
        )
    with opt2:
        lowercase_cer = st.checkbox(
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
        "Jalankan Evaluasi",
        type="primary",
        disabled=sample_to_eval is None,
    ):
        assert sample_to_eval is not None
        progress_bar = st.progress(0.0, text="Memulai evaluasi...")

        def _update_progress(done: int, total: int, msg: str) -> None:
            ratio = done / total if total > 0 else 1.0
            progress_bar.progress(min(max(ratio, 0.0), 1.0), text=msg)

        try:
            eval_result = evaluate_sample(
                sample=sample_to_eval,
                order=order,
                state=state,
                lang=ocr_lang,
                psm=int(ocr_psm),
                lowercase_cer=lowercase_cer,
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
        st.markdown(f"### Hasil Evaluasi — `{result.image_name}`")
        st.caption(
            "PSNR (dB) & SSIM lebih tinggi lebih baik; CER (%) lebih rendah lebih baik."
        )
        st.dataframe(
            [_format_display_row(r) for r in result.rows],
            width="stretch",
            hide_index=True,
        )

        if result.visual_png is not None and result.visual_name is not None:
            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    "Download hasil.csv",
                    result.csv_text.encode("utf-8"),
                    file_name="hasil_evaluasi.csv",
                    mime="text/csv",
                    key="dl_eval_csv",
                )
            with dl2:
                st.download_button(
                    f"Download {result.visual_name}",
                    result.visual_png,
                    file_name=result.visual_name,
                    mime="image/png",
                    key="dl_eval_png",
                )
            with dl3:
                st.download_button(
                    "Download semua (.zip)",
                    _pack_results_zip(result),
                    file_name="evaluation_result.zip",
                    mime="application/zip",
                    key="dl_eval_zip",
                )

            st.markdown("### Perbandingan Visual")
            st.image(result.visual_png, width="stretch")
        else:
            st.download_button(
                "Download hasil.csv",
                result.csv_text.encode("utf-8"),
                file_name="hasil_evaluasi.csv",
                mime="text/csv",
                key="dl_eval_csv_only",
            )


def render_degradation_tab() -> None:
    """Tab Streamlit generator gambar terdegradasi (pixel-aligned) di RAM."""
    st.subheader("Generator Gambar Terdegradasi (Pixel-Aligned, di RAM)")
    st.caption(
        "Upload 1 foto dokumen bersih Anda untuk menghasilkan versi terdegradasi "
        "(kombinasi gelap, blur, dan noise) dalam 3 tingkat keparahan (ringan, sedang, berat) "
        "di RAM. Hasil langsung bisa dikirim ke tab Evaluasi atau diunduh "
        "bila diperlukan."
    )

    u1, u2 = st.columns(2)
    with u1:
        clean_upload = st.file_uploader(
            "Upload 1 foto dokumen bersih",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=False,
            key="deg_clean_upload",
        )
        gt_upload = st.file_uploader(
            "Upload teks ground truth .txt (opsional)",
            type=["txt"],
            accept_multiple_files=False,
            key="deg_gt_upload",
        )
    with u2:
        preset_choice = cast(
            DegradePreset,
            st.selectbox(
                "Tingkat keparahan degradasi",
                list(PRESETS.keys()),
                index=1,
                format_func=str.capitalize,
            ),
        )
        cfg = PRESETS[preset_choice]
        st.caption(
            f"Gelap: gamma={cfg['gamma']}, scale={cfg['brightness_scale']} | "
            f"Blur: kernel={cfg['blur_ksize']}x{cfg['blur_ksize']}, sigma={cfg['blur_sigma']} | "
            f"Noise: sigma={cfg['noise_sigma']}"
        )
        seed_val = int(
            st.number_input("Random seed (reproducible)", min_value=0, value=42, step=1)
        )

    if st.button(
        "Degradasi Foto yang Diupload (di RAM)",
        type="primary",
        disabled=clean_upload is None,
    ):
        assert clean_upload is not None
        clean_img = _decode_image_bytes(clean_upload.getvalue())
        if clean_img is None:
            st.error("Gagal membaca gambar dokumen bersih.")
        else:
            gt_text = (
                gt_upload.getvalue().decode("utf-8", errors="replace")
                if gt_upload is not None
                else None
            )
            generated = DatasetSample(
                name=clean_upload.name,
                degraded=degrade_image(
                    clean_img, preset=preset_choice, seed=seed_val
                ),
                clean=clean_img,
                gt_text=gt_text,
            )
            st.session_state["ram_sample"] = generated
            st.success(
                f"Berhasil mendegradasi `{clean_upload.name}` ({preset_choice}) di RAM. "
                "Buka tab 'Evaluasi' untuk langsung mengujinya."
            )

    ram_sample = cast(DatasetSample | None, st.session_state.get("ram_sample"))
    if ram_sample is not None:
        stem = Path(ram_sample.name).stem
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                f"Download {stem}_degraded.png",
                _encode_png(ram_sample.degraded),
                file_name=f"{stem}_degraded.png",
                mime="image/png",
                key="dl_degraded_png",
            )
        with d2:
            st.download_button(
                "Download paket gambar (.zip)",
                _pack_sample_zip(ram_sample),
                file_name=f"{stem}_{preset_choice}.zip",
                mime="application/zip",
                key="dl_degraded_zip",
            )

        p1, p2 = st.columns(2)
        with p1:
            if ram_sample.clean is not None:
                show(f"Bersih ({ram_sample.name})", ram_sample.clean)
        with p2:
            show(f"Terdegradasi ({ram_sample.name})", ram_sample.degraded)
