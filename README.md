# ChipScan AI: Klasifikasi Cacat pada Komponen PCB Menggunakan MobileNetV2 dan ResNet50 Berbasis Web

[![Live Demo Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chipscan-ai-gdk77rdcjuqhvr6auqi8hz.streamlit.app/)

🌐 **Live Web App:** https://chipscan-ai-gdk77rdcjuqhvr6auqi8hz.streamlit.app/

Proyek **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin** (Kategori: **Technology**) untuk mengklasifikasikan **6 jenis cacat pada Printed Circuit Board (PCB)** dari dataset [`akhatova/pcb-defects`](https://www.kaggle.com/datasets/akhatova/pcb-defects) dengan menerapkan seluruh alur materi **Modul 1 sampai Modul 6**.

> **Status Model Saat Ini:**
> - **ResNet50** (Feature Extraction & Fine-Tuning) dan **Custom CNN** (Baseline & Improved) sudah selesai dilatih & terpasang di `models/` (`chipscan_best_model.keras` = **95.75% Test Accuracy**).
> - **MobileNetV2** (Feature Extraction & Fine-Tuning) sudah ditambahkan lengkap di `notebooks/ChipScan_AI_UAP.ipynb`, `src/preprocessing.py`, dan `src/app.py` — tinggal dijalankan di Google Colab untuk melengkapi perbandingan angka MobileNetV2 vs ResNet50.

## Hasil Eksperimen (Test Set — 447 Sampel ROI)

| Peringkat | Model | Test Loss | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| **1 (Terbaik)** | **2B. ResNet50 Fine-Tuned (Modul 5)** | **0.1834** | **95.75%** | **0.9567** | **0.9565** | **0.9565** |
| 2 | 1A. Custom CNN Baseline (Modul 3) | 0.4010 | 88.81% | 0.8869 | 0.8856 | 0.8856 |
| 3 | 2A. ResNet50 Feature Extraction (Modul 5) | 0.5637 | 78.52% | 0.7777 | 0.7813 | 0.7779 |
| 4 | 1B. Custom CNN Improved (Modul 4) | 1.9402 | 17.23% | 0.0287 | 0.1667 | 0.0490 |

> **Ringkasan Analisis:**
> - **ResNet50 Fine-Tuned** meraih **428/447 benar (95.75%)** dengan akurasi **100%** pada kelas `Missing Hole` (79/79) dan `Open Circuit` (77/77), serta **10/10 benar** pada prediksi sampel acak test set.
> - **Fine-Tuning 30 layer terakhir** (dengan seluruh `BatchNormalization` tetap frozen & LR `1e-5`) menaikkan akurasi uji sebesar **+17.23%** dibanding Feature Extraction saja (78.52% → 95.75%).
> - **Model 1B (Custom CNN Improved)** mengalami *BatchNorm distribution shift* antara data train ber-augmentasi kuat dan validasi bersih sehingga berhenti dini di epoch awal; temuan diagnostik lengkap tersedia di [`ANALISIS_HASIL_UAP.md`](ANALISIS_HASIL_UAP.md).

![Perbandingan Model](models/comparison_chart.png)
![Confusion Matrix Model Terbaik](models/confusion_matrix_best.png)

## 6 Kelas Cacat PCB
1. `missing_hole` — Lubang bor/via hilang (**79/79 = 100.0%**)
2. `open_circuit` — Jalur tembaga terputus (**77/77 = 100.0%**)
3. `short` — Hubung singkat antar jalur (**71/75 = 94.7%**)
4. `spurious_copper` — Sisa/bercak tembaga berlebih (**66/70 = 94.3%**)
5. `mouse_bite` — Lekukan/gerigi pada tepi jalur tembaga (**67/72 = 93.1%**)
6. `spur` — Tonjolan tembaga kecil pada jalur (**68/74 = 91.9%**)

## Pemetaan Konsep Modul 1–6
| Modul | Topik | Penerapan di ChipScan AI |
|---|---|---|
| **Modul 1** | Pengantar ANN | Alur training terstruktur, `SEED=42`, loss, Adam optimizer, epoch/batch, plot akurasi & loss |
| **Modul 2** | Teks & Evaluasi | Normalisasi label kelas/metadata XML, `classification_report`, `confusion_matrix`, uji data baru |
| **Modul 3** | Klasifikasi Citra (CNN) | Crop ROI persegi dari anotasi PASCAL VOC XML + **Model 1A Custom CNN Baseline** |
| **Modul 4** | Overfitting & Underfitting | Eksperimen bertahap **Model 1B Custom CNN Improved** (Data Augmentation khusus train, BatchNorm, Dropout, L2, EarlyStopping, ReduceLROnPlateau) & analisis kurva training vs validation |
| **Modul 5** | Transfer Learning | `remove_corrupt_images`, EDA, **ResNet50 & MobileNetV2** (Feature Extraction / Network Surgery & Fine-Tuning 30 layer terakhir, BatchNorm tetap frozen), prediksi 10 sampel acak |
| **Modul 6** | Web Deployment | Manajemen dependensi **PDM** (`pyproject.toml`), konsistensi preprocessing (`src/preprocessing.py` & `model_metadata.json`), dashboard **Streamlit** (`src/app.py`) |

## Struktur Repository
```text
ChipScan-AI/
├── notebooks/
│   └── ChipScan_AI_UAP.ipynb        # Notebook Google Colab (Modul 1–5 + export artefak)
├── src/
│   ├── preprocessing.py             # Helper crop ROI & preprocessing bersama
│   └── app.py                       # Aplikasi web Streamlit (Modul 6)
├── models/
│   ├── chipscan_best_model.keras    # ResNet50 Fine-Tuned inference-only (92.61 MB)
│   ├── chipscan_cnn_improved.keras  # Model 1B pembanding (1.34 MB)
│   ├── class_names.json
│   ├── model_metadata.json
│   ├── model_comparison.csv
│   └── *.png                        # Grafik evaluasi hasil training
├── ANALISIS_HASIL_UAP.md            # Ringkasan analisis & panduan tanya-jawab UAP
├── pyproject.toml                   # Konfigurasi dependensi PDM (Modul 6)
├── requirements.txt
├── .gitignore
└── README.md
```

## Cara Menjalankan Dashboard Streamlit (Lokal)
Dengan **PDM** (sesuai Modul 6):
```bash
pdm install
pdm run app
```
Atau langsung dengan **Streamlit**:
```bash
pip install -r requirements.txt
streamlit run src/app.py
```

> **Catatan Ukuran Model:** `chipscan_best_model.keras` telah dioptimasi untuk *inference-only* (`include_optimizer=False`), sehingga ukurannya turun dari **206.73 MB → 92.61 MB** dengan output prediksi **100% identik (`max_diff = 0.00e+00`)** dan aman di-push langsung ke GitHub.
