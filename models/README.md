# Folder Artefak Model (`models/`)

Setelah selesai menjalankan notebook Google Colab `notebooks/ChipScan_AI_UAP.ipynb`, unduh dan letakkan file artefak berikut ke dalam folder ini agar aplikasi Streamlit (`src/app.py`) dapat langsung memuatnya:

- `chipscan_best_model.keras` — Model dengan performa validasi/uji terbaik (biasanya ResNet50 Fine-Tuned).
- `chipscan_cnn_improved.keras` *(opsional)* — Model Custom CNN + perbaikan Modul 4 untuk perbandingan langsung di UI.
- `class_names.json` — Daftar urutan nama kelas sesuai generator training.
- `model_metadata.json` — Ukuran input (`img_size`), mode preprocessing (`preprocess_mode`), dan ringkasan metrik uji.
- `model_comparison.csv` — Tabel perbandingan performa antar eksperimen.
- `*.png` *(opsional)* — Grafik kurva akurasi/loss, confusion matrix, perbandingan model, dan prediksi 10 sampel acak.
