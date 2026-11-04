import cv2
import numpy as np
import streamlit as st

from visioner.utils.auto_gamma import auto_gamma
from visioner.utils.denoise import denoise
from visioner.utils.equalize import equalize
from visioner.utils.sharpen import sharpen

st.set_page_config(page_title="Visioner", layout="wide")
st.title("Peningkatan Kualitas Foto Dokumen Tubes")

with st.sidebar:
    st.header("Parameter")
    use_gamma = st.checkbox("Koreksi gamma otomatis (gambar gelap)", value=True)
    denoise_strength = st.slider("Denoising strength", 0.0, 30.0, 10.0, 0.5)
    clip_limit = st.slider("CLAHE clip limit", 1.0, 10.0, 2.0, 0.5)
    tile = st.slider("CLAHE tile size", 2, 16, 8)
    amount = st.slider("Sharpen amount", 0.0, 5.0, 1.5, 0.1)
    sigma = st.slider("Sharpen sigma", 0.5, 5.0, 1.5, 0.1)

uploaded = st.file_uploader(
    "Upload gambar dokumen", type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded is None:
    st.info("Upload gambar untuk melihat hasil.")
    st.stop()

img = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("Gagal membaca gambar.")
    st.stop()

with st.spinner("Memproses..."):
    base = auto_gamma(img) if use_gamma else img
    step_denoise = denoise(base, denoise_strength) if denoise_strength > 0 else base
    step_equal = equalize(step_denoise, clip_limit, tile)
    step_sharp = sharpen(step_equal, amount, sigma) if amount > 0 else step_equal

stages = [
    ("Asli", img),
    ("Denoised", step_denoise),
    ("Equalized", step_equal),
    ("Final (sharpened)", step_sharp),
]


def show(label: str, image: np.ndarray) -> None:
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=label, width="stretch")


left, right = st.columns(2)
with left:
    show("Asli", img)
with right:
    show("Final (sharpened)", step_sharp)

with st.expander("Semua tahap"):
    cols = st.columns(len(stages))
    for col, (label, image) in zip(cols, stages):
        with col:
            show(label, image)

ok, buf = cv2.imencode(".png", step_sharp)
if ok:
    st.download_button(
        "Download hasil final", buf.tobytes(), file_name="final.png", mime="image/png"
    )
