"""Dashboard Streamlit ChipScan AI untuk klasifikasi cacat PCB (Modul 6 Deployment).

Jalankan dengan PDM:
    pdm run app
Atau langsung dengan Streamlit:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Pastikan root proyek ada di sys.path agar import relatif aman dari mana pun
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEMO_DIR = PROJECT_ROOT / "demo_samples"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import (  # noqa: E402
    DEFECT_INFO,
    crop_square_roi,
    display_class_name,
    draw_roi_overlay,
    format_class_name,
    get_top_predictions,
    preprocess_for_model,
)

DEFAULT_CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]

st.set_page_config(
    page_title="ChipScan AI — Klasifikasi Cacat PCB",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def list_available_models() -> List[Path]:
    """Cari file model Keras (.keras / .h5) di folder models/."""
    if not MODELS_DIR.exists():
        return []
    files = list(MODELS_DIR.glob("*.keras")) + list(MODELS_DIR.glob("*.h5"))
    return sorted(files, key=lambda p: (0 if "best" in p.name.lower() else 1, p.name))


def load_json_file(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_resource(show_spinner="Memuat model deep learning...")
def load_keras_model(model_path_str: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path_str, compile=False)


def parse_voc_xml(xml_bytes: bytes) -> List[Dict[str, object]]:
    """Baca daftar bounding box cacat dari file anotasi PASCAL VOC XML."""
    root = ET.fromstring(xml_bytes)
    boxes: List[Dict[str, object]] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        bbox_el = obj.find("bndbox")
        if name_el is None or bbox_el is None:
            continue
        try:
            xmin = int(float(bbox_el.findtext("xmin", "0")))
            ymin = int(float(bbox_el.findtext("ymin", "0")))
            xmax = int(float(bbox_el.findtext("xmax", "0")))
            ymax = int(float(bbox_el.findtext("ymax", "0")))
        except ValueError:
            continue
        boxes.append(
            {
                "name": format_class_name(name_el.text or "unknown"),
                "bbox": (xmin, ymin, xmax, ymax),
            }
        )
    return boxes


def resolve_model_config(model_path: Path) -> Tuple[List[str], Tuple[int, int], str, Dict]:
    """Ambil class_names, img_size, dan preprocess_mode agar identik saat training."""
    class_data = load_json_file(MODELS_DIR / "class_names.json")
    metadata = load_json_file(MODELS_DIR / "model_metadata.json") or {}

    if isinstance(class_data, dict) and "class_names" in class_data:
        class_names = [format_class_name(c) for c in class_data["class_names"]]
    elif isinstance(class_data, list):
        class_names = [format_class_name(c) for c in class_data]
    else:
        class_names = DEFAULT_CLASSES

    model_cfg = metadata.get("models", {}).get(model_path.name, {})
    raw_size = model_cfg.get("img_size") or metadata.get("img_size") or [224, 224]
    img_size = (int(raw_size[0]), int(raw_size[1]))

    preprocess_mode = model_cfg.get("preprocess_mode")
    if not preprocess_mode:
        lower_name = model_path.name.lower()
        if "mobilenet" in lower_name:
            preprocess_mode = "mobilenet_v2"
        elif "cnn" in lower_name:
            preprocess_mode = "raw_255"
        elif "resnet" in lower_name:
            preprocess_mode = "resnet_caffe"
        else:
            preprocess_mode = metadata.get("preprocess_mode", "raw_255")

    return class_names, img_size, preprocess_mode, model_cfg or metadata


def render_sidebar() -> Tuple[Optional[Path], float, float]:
    st.sidebar.title("🔬 ChipScan AI")
    st.sidebar.caption("Sistem Klasifikasi Cacat PCB — UAP Pembelajaran Mesin UMM")
    st.sidebar.divider()

    models = list_available_models()
    selected_model: Optional[Path] = None
    if models:
        selected_model = st.sidebar.selectbox(
            "Pilih Model Terlatih",
            options=models,
            format_func=lambda p: p.name,
            help="Letakkan file .keras hasil training Colab di folder models/",
        )
        _, img_size, preprocess_mode, model_cfg = resolve_model_config(selected_model)
        with st.sidebar.expander("Info Konfigurasi Model", expanded=False):
            st.write(f"**Ukuran Input:** `{img_size[0]}×{img_size[1]}×3`")
            st.write(f"**Preprocessing:** `{preprocess_mode}`")
            if "test_accuracy" in model_cfg:
                st.write(f"**Test Accuracy:** `{model_cfg['test_accuracy']:.2%}`")
            if "test_f1_macro" in model_cfg:
                st.write(f"**Macro F1-Score:** `{model_cfg['test_f1_macro']:.2%}`")
    else:
        st.sidebar.warning(
            "Belum ada file `.keras` di folder `models/`. "
            "Jalankan notebook Colab terlebih dahulu lalu salin artefak model ke `models/`."
        )

    st.sidebar.divider()
    st.sidebar.subheader("Pengaturan ROI Crop")
    pad_ratio = st.sidebar.slider(
        "Rasio Padding Konteks",
        min_value=0.0,
        max_value=1.5,
        value=0.5,
        step=0.1,
        help="Tambahan konteks di sekitar bounding box cacat sebelum di-resize ke input model.",
    )
    conf_threshold = st.sidebar.slider(
        "Ambang Keyakinan (Threshold)",
        min_value=0.1,
        max_value=0.95,
        value=0.5,
        step=0.05,
        help="Jika probabilitas tertinggi di bawah ambang ini, tampilkan peringatan inspeksi manual.",
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**6 Kelas Cacat PCB:**\n"
        "- Missing Hole\n"
        "- Mouse Bite\n"
        "- Open Circuit\n"
        "- Short Circuit\n"
        "- Spur\n"
        "- Spurious Copper"
    )
    return selected_model, pad_ratio, conf_threshold


def render_prediction_tab(
    selected_model: Optional[Path],
    pad_ratio: float,
    conf_threshold: float,
) -> None:
    st.subheader("Klasifikasi Cacat Citra PCB")
    st.write(
        "Unggah gambar ROI cacat PCB secara langsung, atau unggah gambar PCB penuh "
        "lalu tentukan area cacat menggunakan koordinat manual maupun file anotasi XML (PASCAL VOC)."
    )

    mode = st.radio(
        "Mode Input Gambar",
        options=[
            "Gambar Crop ROI Langsung",
            "Coba Contoh Demo Bawaan",
            "Gambar PCB Penuh + Crop Manual",
            "Gambar PCB Penuh + File XML",
        ],
        horizontal=True,
    )

    uploaded_img = None
    uploaded_xml = None
    selected_demo_path: Optional[Path] = None

    if mode == "Coba Contoh Demo Bawaan":
        demo_files = sorted(DEMO_DIR.glob("*.png")) if DEMO_DIR.exists() else []
        if not demo_files:
            st.warning("Folder `demo_samples/` belum tersedia.")
            return
        selected_demo_path = st.selectbox(
            "Pilih Gambar Contoh Cacat PCB (Test Set Asli)",
            options=demo_files,
            format_func=lambda p: f"{p.stem} ({display_class_name(p.stem.rsplit('_', 1)[0])})",
        )
    else:
        col_up1, col_up2 = st.columns([2, 1])
        with col_up1:
            uploaded_img = st.file_uploader(
                "Unggah Citra PCB (JPG/PNG)",
                type=["jpg", "jpeg", "png", "bmp"],
            )
        if mode == "Gambar PCB Penuh + File XML":
            with col_up2:
                uploaded_xml = st.file_uploader("Unggah Anotasi XML (opsional)", type=["xml"])

    if selected_demo_path is not None:
        pil_img = Image.open(selected_demo_path).convert("RGB")
        true_demo_label = format_class_name(selected_demo_path.stem.rsplit("_", 1)[0])
        st.image(pil_img, caption=f"Contoh Demo: {selected_demo_path.name} ({pil_img.size[0]}×{pil_img.size[1]}px)", width=280)
    elif uploaded_img is not None:
        pil_img = Image.open(uploaded_img).convert("RGB")
        true_demo_label = None
    else:
        st.info("Silakan unggah citra PCB atau pilih mode **Coba Contoh Demo Bawaan** untuk memulai prediksi.")
        return

    img_w, img_h = pil_img.size
    roi_images: List[Tuple[str, Image.Image, Optional[Tuple[int, int, int, int]], Optional[str]]] = []

    if mode == "Coba Contoh Demo Bawaan":
        roi_images.append((f"Demo: {selected_demo_path.name}", pil_img, None, true_demo_label))
    elif mode == "Gambar Crop ROI Langsung":
        roi_images.append(("ROI Input", pil_img, None, None))
    elif mode == "Gambar PCB Penuh + Crop Manual":
        st.markdown("##### Pilih Area ROI Cacat pada PCB")
        c1, c2, c3 = st.columns(3)
        with c1:
            cx = st.slider("Pusat X (piksel)", 0, img_w, img_w // 2)
        with c2:
            cy = st.slider("Pusat Y (piksel)", 0, img_h, img_h // 2)
        with c3:
            default_box = min(200, min(img_w, img_h))
            box_size = st.slider("Ukuran Kotak (piksel)", 32, max(64, min(img_w, img_h)), default_box)

        half = box_size // 2
        bbox = (max(0, cx - half), max(0, cy - half), min(img_w, cx + half), min(img_h, cy + half))
        roi_crop = crop_square_roi(pil_img, bbox, pad_ratio=pad_ratio)
        roi_images.append(("ROI Manual", roi_crop, bbox, None))

        pv1, pv2 = st.columns([2, 1])
        with pv1:
            st.image(draw_roi_overlay(pil_img, bbox, "ROI"), caption=f"Preview PCB ({img_w}×{img_h}px)", width="stretch")
        with pv2:
            st.image(roi_crop, caption=f"Hasil Crop ROI ({roi_crop.size[0]}×{roi_crop.size[1]}px)", width="stretch")
    else:
        if not uploaded_xml:
            st.warning("Unggah file `.xml` PASCAL VOC yang berpasangan dengan gambar PCB ini.")
            st.image(pil_img, caption=f"PCB Penuh ({img_w}×{img_h}px)", width="stretch")
            return
        try:
            boxes = parse_voc_xml(uploaded_xml.getvalue())
        except ET.ParseError as exc:
            st.error(f"Gagal membaca file XML: {exc}")
            return
        if not boxes:
            st.warning("Tidak ditemukan tag `<object>` valid di file XML tersebut.")
            return
        for idx, item in enumerate(boxes, start=1):
            bbox = item["bbox"]
            true_label = item["name"]
            crop = crop_square_roi(pil_img, bbox, pad_ratio=pad_ratio)
            roi_images.append((f"Objek #{idx}", crop, bbox, true_label))

    st.divider()
    if selected_model is None:
        st.warning(
            "Model belum tersedia di `models/`. Preview ROI tetap berjalan, "
            "tetapi prediksi belum dapat dijalankan sebelum file `.keras` ditambahkan."
        )
        return

    if st.button("🚀 Jalankan Klasifikasi", type="primary", width="stretch"):
        class_names, img_size, preprocess_mode, _ = resolve_model_config(selected_model)
        try:
            model = load_keras_model(str(selected_model))
        except Exception as exc:
            st.error(f"Gagal memuat model `{selected_model.name}`: {exc}")
            return

        for title, crop_img, bbox, true_label in roi_images:
            input_tensor = preprocess_for_model(
                crop_img,
                img_size=img_size,
                preprocess_mode=preprocess_mode,
            )
            preds = model.predict(input_tensor, verbose=0)[0]
            top_preds = get_top_predictions(preds, class_names, top_k=len(class_names))
            best = top_preds[0]
            pred_key = best["class_key"]
            pred_label = best["class_label"]
            pred_prob = best["probability"]

            with st.container(border=True):
                res_col1, res_col2 = st.columns([1, 2])
                with res_col1:
                    st.image(crop_img, caption=f"{title} (input ke model: {img_size[0]}×{img_size[1]})", width="stretch")
                    if bbox is not None:
                        st.caption(f"Bounding Box: `{bbox}`")
                with res_col2:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Prediksi Utama", pred_label)
                    m2.metric("Tingkat Keyakinan", f"{pred_prob:.2%}")
                    if true_label:
                        status_ok = true_label == pred_key
                        m3.metric(
                            "Ground Truth",
                            display_class_name(true_label),
                            delta="BENAR" if status_ok else "SALAH",
                            delta_color="normal" if status_ok else "inverse",
                        )
                    else:
                        info_lvl = DEFECT_INFO.get(pred_key, {}).get("tingkat", "-")
                        m3.metric("Tingkat Keparahan", info_lvl)

                    if pred_prob < conf_threshold:
                        st.warning(
                            f"Keyakinan model ({pred_prob:.1%}) di bawah ambang `{conf_threshold:.0%}`. "
                            "Disarankan verifikasi visual manual oleh operator QC."
                        )

                    chart_df = pd.DataFrame(
                        {
                            "Kelas Cacat": [item["class_label"] for item in top_preds],
                            "Probabilitas (%)": [round(item["probability"] * 100.0, 2) for item in top_preds],
                        }
                    ).set_index("Kelas Cacat")
                    st.bar_chart(chart_df, height=220)

                    info = DEFECT_INFO.get(pred_key)
                    if info:
                        with st.expander(f"Detail & Rekomendasi QC — {info['judul']}", expanded=True):
                            st.write(f"**Deskripsi:** {info['deskripsi']}")
                            st.write(f"**Dampak Teknis:** {info['dampak']}")
                            st.write(f"**Rekomendasi Tindakan:** {info['rekomendasi']}")


def render_evaluation_tab() -> None:
    st.subheader("Evaluasi & Perbandingan Eksperimen Model")
    comp_path = MODELS_DIR / "model_comparison.csv"
    if comp_path.exists():
        df_comp = pd.read_csv(comp_path)
        st.dataframe(df_comp, width="stretch", hide_index=True)

        numeric_cols = [c for c in ["Test Accuracy", "Macro F1", "Macro Precision", "Macro Recall"] if c in df_comp.columns]
        if numeric_cols and "Model" in df_comp.columns:
            st.markdown("##### Grafik Perbandingan Metrik Uji")
            st.bar_chart(df_comp.set_index("Model")[numeric_cols], height=320)
    else:
        st.info(
            "File `models/model_comparison.csv` belum ditemukan. "
            "Jalankan notebook Google Colab untuk mengekspor hasil perbandingan model ke folder `models/`."
        )

    plot_candidates = [
        ("comparison_chart.png", "Perbandingan Performa Seluruh Model"),
        ("learning_curves_resnet.png", "Kurva Training & Validation — ResNet50"),
        ("learning_curves_mobilenetv2.png", "Kurva Training & Validation — MobileNetV2"),
        ("learning_curves_cnn.png", "Kurva Training & Validation — Custom CNN"),
        ("confusion_matrix_best.png", "Confusion Matrix — Model Terbaik (Test Set)"),
        ("sample_predictions_test.png", "Prediksi 10 Sampel Acak Data Uji"),
    ]
    found_plots = [(MODELS_DIR / fname, caption) for fname, caption in plot_candidates if (MODELS_DIR / fname).exists()]
    if found_plots:
        st.divider()
        st.markdown("##### Visualisasi Hasil Pelatihan (Dari Notebook Colab)")
        cols = st.columns(2)
        for i, (img_path, caption) in enumerate(found_plots):
            with cols[i % 2]:
                st.image(str(img_path), caption=caption, width="stretch")


def render_guide_tab() -> None:
    st.subheader("Panduan 6 Kelas Cacat PCB (akhatova/pcb-defects)")
    cols = st.columns(2)
    for idx, (key, info) in enumerate(DEFECT_INFO.items()):
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"#### {info['judul']}")
                st.caption(f"Label folder/XML: `{key}`  |  Keparahan: **{info['tingkat']}**")
                st.write(f"**Deskripsi:** {info['deskripsi']}")
                st.write(f"**Dampak:** {info['dampak']}")
                st.write(f"**Tindakan QC:** {info['rekomendasi']}")


def render_about_tab() -> None:
    st.subheader("Keterkaitan Proyek ChipScan AI dengan Modul 1–6")
    mapping_df = pd.DataFrame(
        [
            {
                "Modul": "Modul 1 — Pengantar ANN",
                "Konsep yang Dipelajari": "FNN, epoch, batch size, loss, optimizer Adam, split data, kurva akurasi/loss",
                "Implementasi di ChipScan AI": "Pipeline pelatihan iteratif terstruktur, SEED=42, Dense classifier head, monitoring metrik per epoch",
            },
            {
                "Modul": "Modul 2 — Klasifikasi Teks & Evaluasi",
                "Konsep yang Dipelajari": "Pembersihan/normalisasi teks, label mapping, confusion matrix, classification report",
                "Implementasi di ChipScan AI": "Normalisasi nama kelas XML & metadata deskripsi cacat + evaluasi laporan klasifikasi lengkap & uji data baru",
            },
            {
                "Modul": "Modul 3 — Klasifikasi Citra (CNN)",
                "Konsep yang Dipelajari": "Conv2D, MaxPooling2D, Flatten, Dense, resizing, normalisasi, callbacks",
                "Implementasi di ChipScan AI": "ROI crop persegi dari anotasi PASCAL VOC XML + Model 1A Custom CNN Baseline (6 kelas softmax)",
            },
            {
                "Modul": "Modul 4 — Overfitting & Underfitting",
                "Konsep yang Dipelajari": "Regularisasi L2, Dropout, BatchNorm, Data Augmentation, EarlyStopping, tuning bertahap",
                "Implementasi di ChipScan AI": "Eksperimen bertahap Model 1A vs Model 1B (Augmentasi khusus train, BatchNorm, Dropout, L2, EarlyStopping, ReduceLROnPlateau)",
            },
            {
                "Modul": "Modul 5 — Transfer Learning",
                "Konsep yang Dipelajari": "Pre-trained CNN ImageNet, Network Surgery, Fine-Tuning, remove_corrupt_images, EDA, 10 prediksi acak",
                "Implementasi di ChipScan AI": "Perbandingan ResNet50 & MobileNetV2 (Feature Extraction & Fine-Tuning 30 layer terakhir, BN tetap frozen)",
            },
            {
                "Modul": "Modul 6 — Deployment Web",
                "Konsep yang Dipelajari": "PDM (pyproject.toml), simpan model & preprocessing konsisten, dashboard Streamlit",
                "Implementasi di ChipScan AI": "Struktur PDM + helper preprocessing.py bersama + model_metadata.json + aplikasi web Streamlit ini",
            },
        ]
    )
    st.table(mapping_df)

    st.markdown("##### Catatan Anti Data Leakage")
    st.info(
        "Pembagian dataset **Train (70%) / Validation (15%) / Test (15%)** dilakukan berdasarkan "
        "**file gambar PCB asal** (bukan per potongan crop acak). Dengan demikian, potongan cacat dari "
        "papan PCB yang sama tidak pernah muncul sekaligus di data latih dan data uji, sehingga hasil "
        "evaluasi benar-benar merefleksikan kemampuan generalisasi model pada papan PCB baru."
    )


def main() -> None:
    st.title("🔬 ChipScan AI — Klasifikasi Cacat pada Komponen PCB")
    st.caption(
        "Perbandingan **MobileNetV2 & ResNet50 (Transfer Learning, Modul 5)** serta baseline **Custom CNN (Modul 3–4)** "
        "dengan deployment **PDM + Streamlit (Modul 6)**."
    )

    selected_model, pad_ratio, conf_threshold = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔍 Klasifikasi Cacat",
            "📊 Evaluasi & Perbandingan",
            "📚 Panduan Kelas Cacat",
            "🧩 Pemetaan Modul 1–6",
        ]
    )
    with tab1:
        render_prediction_tab(selected_model, pad_ratio, conf_threshold)
    with tab2:
        render_evaluation_tab()
    with tab3:
        render_guide_tab()
    with tab4:
        render_about_tab()


if __name__ == "__main__":
    main()
