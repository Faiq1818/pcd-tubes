import os
import shutil
import subprocess

import cv2
import numpy as np


def compute_psnr(reference: np.ndarray, target: np.ndarray) -> float:
    """Hitung Peak Signal-to-Noise Ratio (dB) antara citra referensi dan target."""
    if reference.shape != target.shape:
        raise ValueError(
            f"Ukuran citra tidak sama untuk PSNR: reference={reference.shape}, "
            f"target={target.shape}"
        )
    if np.array_equal(reference, target):
        return float("inf")
    return float(cv2.PSNR(reference, target))


def _ssim_single_channel(ref: np.ndarray, tgt: np.ndarray) -> float:
    """Hitung SSIM 2D standar Wang et al. (2004) dengan jendela Gaussian 11x11."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    img1 = ref.astype(np.float64)
    img2 = tgt.astype(np.float64)

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator
    return float(ssim_map.mean())


def compute_ssim(reference: np.ndarray, target: np.ndarray) -> float:
    """Hitung Structural Similarity Index (SSIM) grayscale dalam rentang [-1, 1]."""
    if reference.shape != target.shape:
        raise ValueError(
            f"Ukuran citra tidak sama untuk SSIM: reference={reference.shape}, "
            f"target={target.shape}"
        )

    ref_gray = (
        reference
        if reference.ndim == 2
        else cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    )
    tgt_gray = (
        target if target.ndim == 2 else cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    )
    return _ssim_single_channel(ref_gray, tgt_gray)


def normalize_text(text: str, lowercase: bool = False) -> str:
    """Normalisasi spasi/baris baru agar perhitungan CER konsisten."""
    normalized = " ".join(text.split())
    return normalized.lower() if lowercase else normalized


def levenshtein_distance(ref: str, hyp: str) -> int:
    """Hitung jarak edit Levenshtein tingkat karakter dengan ruang O(min(m, n))."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    if not hyp:
        return len(ref)

    prev = list(range(len(hyp) + 1))
    for i, c_ref in enumerate(ref, start=1):
        curr = [i]
        for j, c_hyp in enumerate(hyp, start=1):
            cost = 0 if c_ref == c_hyp else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(
    reference_text: str, hypothesis_text: str, lowercase: bool = False
) -> float:
    """Hitung Character Error Rate (CER) = (S + D + I) / N."""
    ref = normalize_text(reference_text, lowercase=lowercase)
    hyp = normalize_text(hypothesis_text, lowercase=lowercase)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def is_tesseract_available() -> bool:
    """Periksa apakah binary Tesseract OCR tersedia di sistem."""
    return shutil.which("tesseract") is not None


def run_ocr(img: np.ndarray, lang: str = "eng", psm: int = 6) -> str:
    """Jalankan Tesseract OCR melalui stdin/stdout tanpa file sementara."""
    resolved = shutil.which("tesseract")
    if resolved is None:
        raise RuntimeError(
            "Binary 'tesseract' tidak ditemukan di PATH. "
            "Pasang Tesseract OCR terlebih dahulu, misalnya:\n"
            "  - NixOS : nix-shell -p tesseract  (atau tambahkan pkgs.tesseract)\n"
            "  - Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-ind\n"
            "  - Arch  : sudo pacman -S tesseract tesseract-data-eng tesseract-data-ind"
        )

    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Gagal mengonversi citra ke PNG untuk OCR.")

    env = os.environ.copy()
    env.setdefault("OMP_THREAD_LIMIT", "1")

    cmd = [resolved, "stdin", "stdout", "-l", lang, "--psm", str(psm)]
    try:
        proc = subprocess.run(
            cmd,
            input=encoded.tobytes(),
            capture_output=True,
            check=False,
            env=env,
            timeout=60.0,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Tesseract melebihi batas waktu 60 detik.") from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Tesseract gagal dijalankan (kode {proc.returncode}): {err}")

    return proc.stdout.decode("utf-8", errors="replace").strip()
