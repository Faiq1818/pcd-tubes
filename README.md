# Visioner — Peningkatan Kualitas Foto Dokumen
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
