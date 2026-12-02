import cv2
import numpy as np
import streamlit as st

from visioner.evaluation.views import (
    render_batch_evaluation_tab,
    render_degradation_tab,
)
from visioner.pipeline import STAGES, run_pipeline
from visioner.ui import render_stage_controls, show

st.set_page_config(page_title="Visioner", layout="wide")
st.title("Peningkatan Kualitas Foto Dokumen")

order, state = render_stage_controls()
active_keys = [k for k in order if state[k]["enabled"]]

tab_demo, tab_eval, tab_degrade = st.tabs(
    [
        "Demo Pipeline",
        "Evaluasi & Ablasi",
        "Generator Degradasi Dataset",
    ]
)

with tab_demo:
    uploaded = st.file_uploader(
        "Upload gambar dokumen (buram / gelap)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded is None:
        st.info(
            "Upload gambar dokumen untuk melihat hasil pemrosesan dan perbandingan."
        )
    else:
        img = cv2.imdecode(
            np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR
        )
        if img is None:
            st.error("Gagal membaca gambar.")
        else:
            with st.spinner("Memproses..."):
                results = run_pipeline(img, order, state)

            final_key = active_keys[-1] if active_keys else None
            final = results[final_key] if final_key else img

            if not results:
                st.info("Semua tahap dimatikan. Gambar asli ditampilkan apa adanya.")
            st.caption(
                "Urutan pipeline: " + " -> ".join(active_keys)
                if active_keys
                else "Tidak ada tahap aktif."
            )

            left, right = st.columns(2)
            with left:
                show("Asli", img)
            with right:
                show("Final", final)

            with st.expander("Hasil per tahap (hanya tahap aktif)"):
                if active_keys:
                    cols = st.columns(len(active_keys))
                    for col, key in zip(cols, active_keys, strict=True):
                        with col:
                            show(STAGES[key]["label"], results[key])
                else:
                    st.caption("Tidak ada tahap yang aktif.")

            ok, buf = cv2.imencode(".png", final)
            if ok:
                st.download_button(
                    "Download hasil final",
                    buf.tobytes(),
                    file_name="final.png",
                    mime="image/png",
                )

with tab_eval:
    render_batch_evaluation_tab(state)

with tab_degrade:
    render_degradation_tab()
