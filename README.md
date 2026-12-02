# Visioner — Peningkatan Kualitas Foto Dokumen

Aplikasi Streamlit untuk proyek Tugas Besar Pengolahan Citra Digital (IF25-40410): peningkatan kualitas foto dokumen yang buram atau gelap, lengkap dengan pembanding **baseline Global Histogram Equalization (GHE)**, evaluasi kuantitatif (**PSNR, SSIM, CER OCR**), **studi ablasi**, dan **generator degradasi dataset** — semuanya berjalan di RAM tanpa menulis file otomatis ke disk kecuali Anda menekan tombol unduh.

## Struktur Proyek

```text
src/visioner/
├── app.py                  # Entrypoint Streamlit utama
├── pipeline.py             # Konfigurasi & eksekusi pipeline pengolahan citra
├── ui.py                   # Komponen kontrol sidebar & tampilan citra
├── utils/                  # Operasi citra murni
│   ├── auto_gamma.py       # Koreksi gamma otomatis
│   ├── denoise.py          # Denoising Non-Local Means
│   ├── equalize.py         # Adaptive Histogram Equalization (CLAHE)
│   ├── sharpen.py          # Penajaman Unsharp Mask
│   └── baseline.py         # Baseline Global Histogram Equalization (GHE)
└── evaluation/             # Modul khusus evaluasi, metrik & ablasi (in-memory)
    ├── metrics.py          # PSNR, SSIM, OCR (Tesseract), CER
    ├── degrade.py          # Generator degradasi dataset di RAM
    ├── runner.py           # Eksekusi batch 8 skenario & studi ablasi di RAM
    ├── report.py           # Pembuatan CSV, laporan Markdown, & PNG perbandingan di RAM
    └── views.py            # Komponen UI Streamlit khusus evaluasi & ablasi
```

## Dependensi

- [uv](https://docs.astral.sh/uv/)
- Python `>=3.14`
- **Tesseract OCR** (dibutuhkan untuk metrik **CER**):
  - **NixOS**: `nix-shell -p tesseract` atau tambahkan `pkgs.tesseract` ke konfigurasi Nix.
  - **Ubuntu/Debian**: `sudo apt install tesseract-ocr tesseract-ocr-ind`
  - **Arch Linux**: `sudo pacman -S tesseract tesseract-data-eng tesseract-data-ind`

## Menjalankan Aplikasi

```bash
make
# atau
uv run streamlit run src/visioner/app.py
```

Seluruh fitur tersedia di antarmuka Streamlit melalui 3 tab:
1. **Demo Pipeline** — upload foto uji, atur urutan & parameter tahap di sidebar, bandingkan **Asli vs Final**, lihat hasil per tahap, dan unduh hasil PNG.
2. **Evaluasi & Ablasi** — upload dataset uji Anda (atau pakai langsung hasil dari tab Generator Degradasi), jalankan 8 skenario otomatis (Raw, Baseline GHE, Full Pipeline, 4 ablasi lepas tahap, dan 1 ablasi urutan) dengan metrik **PSNR, SSIM, dan CER OCR**, lihat tabel laporan + pratinjau perbandingan di web, lalu unduh `summary.csv`, `per_image.csv`, `report.md`, gambar PNG, atau paket `.zip` bila diperlukan.
3. **Generator Degradasi Dataset** — upload foto dokumen bersih untuk membuat pasangan gambar terdegradasi (*pixel-aligned*) di RAM agar bisa langsung dievaluasi atau diunduh sebagai `.zip`.

## Pemeriksaan Kode

```bash
make lint
```
