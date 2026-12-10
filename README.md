# Visioner — Peningkatan Kualitas Foto Dokumen

Aplikasi Streamlit untuk proyek Tugas Besar Pengolahan Citra Digital (IF25-40410): peningkatan kualitas foto dokumen yang buram atau gelap, lengkap dengan evaluasi kuantitatif (**PSNR, SSIM, CER OCR**) untuk pipeline pilihan Anda di sidebar, serta **generator degradasi** — semuanya berjalan di RAM tanpa menulis file otomatis ke disk kecuali Anda menekan tombol unduh.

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
│   └── baseline.py         # Utilitas Global Histogram Equalization (GHE)
└── evaluation/             # Modul evaluasi & metrik (in-memory)
    ├── metrics.py          # PSNR, SSIM, OCR (Tesseract), CER
    ├── degrade.py          # Generator degradasi gambar di RAM
    ├── runner.py           # Eksekusi evaluasi 1 gambar sesuai pipeline sidebar di RAM
    ├── report.py           # Pembuatan CSV & PNG perbandingan side-by-side di RAM
    └── views.py            # Komponen UI Streamlit khusus evaluasi & degradasi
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
2. **Evaluasi** — upload 1 gambar uji (atau pakai langsung hasil dari tab Generator Degradasi), jalankan evaluasi untuk pipeline aktif yang Anda pilih & atur di sidebar (urutan, checkbox, dan slider) dibandingkan dengan **Input Asli** dan **Baseline Klasik (Global Histogram Equalization / GHE)** dengan metrik **PSNR, SSIM, dan CER OCR**, lihat tabel hasil + pratinjau perbandingan visual di web, lalu unduh `hasil_evaluasi.csv`, gambar PNG perbandingan, atau paket `.zip` bila diperlukan.
3. **Generator Degradasi** — upload 1 foto dokumen bersih untuk membuat versi terdegradasi (*pixel-aligned*) di RAM agar bisa langsung dievaluasi atau diunduh sebagai PNG/`.zip`.

## Pemeriksaan Kode

```bash
make lint
```
