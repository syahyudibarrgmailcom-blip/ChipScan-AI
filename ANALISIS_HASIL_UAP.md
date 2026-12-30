# Ringkasan Analisis Hasil & Contekan Tanya-Jawab UAP — ChipScan AI

Dokumen ini merangkum hasil training asli dari `notebooks/ChipScan_AI_UAP.ipynb` untuk memudahkan penjelasan saat evaluasi UAP.

## 1. Perbandingan Hasil Akhir (Test Set = 447 ROI dari Papan PCB Berbeda)

| Model | Test Loss | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **2B. ResNet50 Fine-Tuned (Modul 5)** | **0.1834** | **95.75%** | **0.9567** | **0.9565** | **0.9565** |
| 1A. Custom CNN Baseline (Modul 3) | 0.4010 | 88.81% | 0.8869 | 0.8856 | 0.8856 |
| 2A. ResNet50 Feature Extraction (Modul 5) | 0.5637 | 78.52% | 0.7777 | 0.7813 | 0.7779 |
| 1B. Custom CNN Improved (Modul 4) | 1.9402 | 17.23% | 0.0287 | 0.1667 | 0.0490 |

## 2. Analisis Per Kelas — Model Terbaik (`2B. ResNet50 Fine-Tuned`)
Dari `models/confusion_matrix_best.png` (**428 benar dari 447 total ROI**):

| Kelas | Benar / Total | Recall | Kesalahan Utama |
|---|---:|---:|---|
| Missing Hole | 79 / 79 | **100.0%** | Tidak ada |
| Open Circuit | 77 / 77 | **100.0%** | Tidak ada |
| Short | 71 / 75 | 94.7% | 2 → Open Circuit, 2 → Spurious Copper |
| Spurious Copper | 66 / 70 | 94.3% | 3 → Short, 1 → Spur |
| Mouse Bite | 67 / 72 | 93.1% | 4 → Spur, 1 → Open Circuit |
| Spur | 68 / 74 | 91.9% | 4 → Mouse Bite, 2 → Spurious Copper |

**Insight penting:** Kesalahan paling banyak terjadi di antara pasangan cacat yang **morfologinya sangat mirip** (`Mouse Bite` ↔ `Spur` masing-masing 4 sampel, karena keduanya berupa anomali tepi jalur tembaga berukuran kecil; serta `Spurious Copper` ↔ `Short`, karena bercak tembaga berlebih dapat terlihat menyerupai jembatan jalur).

## 3. Kenapa Model 2B Jauh Mengungguli Model 2A?
- Pada **2A (Feature Extraction)**, bobot ResNet50 masih dibekukan pada representasi fitur *ImageNet* (objek sehari-hari seperti kucing, mobil, dsb.). Akurasi mentok di **78.52%** (Loss 0.5637).
- Pada **2B (Fine-Tuning)**, tepat setelah epoch ke-20 kita membuka **30 layer terakhir ResNet50** (dengan seluruh `BatchNormalization` tetap dibekukan) dan memakai learning rate kecil (`1e-5`).
- Hasilnya terlihat sangat jelas pada `models/learning_curves_resnet.png`: **Validation Accuracy langsung melompat dari ~78% menjadi ~92.5%**, Validation Loss turun stabil dari ~0.56 ke ~0.22, dan pada Test Set mencapai **95.75% (+17.23%)**!

## 4. Kenapa Model 1B (Custom CNN Improved) Drop ke 17.23%?
Ini adalah poin diskusi **Modul 4** yang sangat bagus untuk disampaikan secara jujur dan teknis:
- Pada `models/learning_curves_cnn.png`, `Training Accuracy` naik (29% → 46%) dan `Training Loss` turun (1.71 → 1.35), tetapi `Validation Accuracy` datar di **~15.4%** dan `Validation Loss` naik tajam (1.95 → 3.63).
- **Penyebab teknis:** Kombinasi **`BatchNormalization` + `Dropout` setelah tiap blok konvolusi + `GlobalAveragePooling2D` + augmentasi train cukup kuat (`RandomContrast`, `RandomRotation`, `RandomZoom`)** memicu *BatchNorm statistics mismatch* antara batch training (teraugmentasi) dan validation (bersih) pada `batch_size=32`, sehingga `ModelCheckpoint` menyimpan bobot epoch awal yang masih kolaps ke 1 kelas.
- **Saran perbaikan (iterasi berikutnya):** Hapus `Dropout` di antara layer konvolusi & `BatchNormalization`, kurangi kekuatan `RandomContrast` atau gunakan `LayerNormalization`, naikkan `patience` `EarlyStopping`, atau perbesar kapasitas fitur sebelum pooling.

## 5. Poin Penting Arsitektur & Deployment (Modul 1–6)
1. **Anti Data Leakage:** Split 70% Train / 15% Val / 15% Test dilakukan di level **`board_id`** (gambar PCB asal), dan folder `rotation/` dikecualikan agar tidak ada duplikat rotasi lintas split.
2. **Crop ROI Persegi:** Gambar PCB penuh beresolusi besar (~3000×1500 px) dengan cacat kecil; cropping ROI dengan padding konteks 50% (min 32 px) berbentuk persegi menjaga detail dan rasio aspek cacat tetap utuh.
3. **Konsistensi Preprocessing (Modul 6):** `resnet_preprocess_input` dijalankan di pipeline `tf.data` (tanpa layer `Lambda`) dan dicocokkan persis oleh `src/preprocessing.py` (`max_diff = 0.00e+00`), dengan konfigurasi tersimpan di `models/model_metadata.json`.
4. **Optimasi Ukuran Deployment:** `chipscan_best_model.keras` disimpan ulang dengan `include_optimizer=False` sehingga ukurannya turun dari **206.73 MB → 92.61 MB** (identik bit-for-bit, `max_diff = 0.00e+00`) agar cepat dimuat Streamlit dan lolos batas 100 MB GitHub.
