"""Helper preprocessing bersama antara proses training (notebook) dan serving (Streamlit).

Menjaga konsistensi pra-pemrosesan sesuai prinsip Modul 6 agar input gambar baru
diperlakukan identik dengan data saat pelatihan.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "missing_hole": "Missing Hole",
    "mouse_bite": "Mouse Bite",
    "open_circuit": "Open Circuit",
    "short": "Short Circuit",
    "spur": "Spur",
    "spurious_copper": "Spurious Copper",
}

DEFECT_INFO: Dict[str, Dict[str, str]] = {
    "missing_hole": {
        "judul": "Missing Hole (Lubang Bor Hilang)",
        "tingkat": "Tinggi (Kritis)",
        "deskripsi": "Lubang via atau pad yang seharusnya dibor tidak ditemukan pada posisi jalur PCB.",
        "dampak": "Komponen through-hole tidak dapat dipasang dan koneksi antar-layer terputus.",
        "rekomendasi": "Periksa file Gerber/drill map, jarum bor patah, serta kalibrasi mesin CNC drilling.",
    },
    "mouse_bite": {
        "judul": "Mouse Bite (Gigitan Tikus / Tepi Terkikis)",
        "tingkat": "Sedang - Tinggi",
        "deskripsi": "Terdapat lekukan kecil atau gerigi tidak beraturan pada tepi jalur tembaga (trace).",
        "dampak": "Lebar jalur berkurang sehingga resistansi meningkat dan berisiko putus akibat panas.",
        "rekomendasi": "Evaluasi proses etching (konsentrasi larutan/waktu) dan kualitas laminasi photoresist.",
    },
    "open_circuit": {
        "judul": "Open Circuit (Rangkaian Terputus)",
        "tingkat": "Tinggi (Kritis)",
        "deskripsi": "Jalur tembaga terputus atau retak sehingga aliran listrik tidak dapat melewati lintasan tersebut.",
        "dampak": "Board gagal berfungsi total pada sinyal atau catu daya terkait.",
        "rekomendasi": "Tolak unit untuk rework/scrap; cek kebocoran masker UV, goresan fisik, atau over-etching.",
    },
    "short": {
        "judul": "Short Circuit (Hubung Singkat)",
        "tingkat": "Tinggi (Kritis)",
        "deskripsi": "Dua jalur tembaga atau pad yang seharusnya terpisah terhubung secara tidak sengaja.",
        "dampak": "Berisiko menyebabkan arus berlebih, panas ekstrem, hingga kerusakan komponen IC.",
        "rekomendasi": "Segera pisahkan unit dari lini perakitan; inspeksi proses developing dan under-etching.",
    },
    "spur": {
        "judul": "Spur (Tonjolan Tembaga)",
        "tingkat": "Sedang",
        "deskripsi": "Tonjolan logam runcing kecil yang menempel pada sisi jalur tembaga.",
        "dampak": "Mengurangi jarak isolasi (clearance) dan berpotensi memicu short atau noise sinyal.",
        "rekomendasi": "Periksa kontaminasi debu pada film photomask dan kestabilan proses etching.",
    },
    "spurious_copper": {
        "judul": "Spurious Copper (Sisa Tembaga Berlebih)",
        "tingkat": "Sedang - Tinggi",
        "deskripsi": "Bercak atau potongan tembaga sisa yang tertinggal di area isolasi PCB.",
        "dampak": "Dapat menjembatani dua jalur berdekatan atau mengganggu impedansi frekuensi tinggi.",
        "rekomendasi": "Perkuat inspeksi AOI sebelum solder mask dan optimalkan pembilasan pasca-etching.",
    },
}


def format_class_name(raw_name: str) -> str:
    """Normalisasi nama kelas menjadi snake_case huruf kecil."""
    return "_".join(raw_name.strip().lower().replace("-", "_").split())


def display_class_name(raw_name: str) -> str:
    """Ubah nama kelas snake_case menjadi label yang mudah dibaca."""
    norm = format_class_name(raw_name)
    return CLASS_DISPLAY_NAMES.get(norm, norm.replace("_", " ").title())


def crop_square_roi(
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
    pad_ratio: float = 0.5,
    min_pad: int = 32,
    fill_color: Tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Potong ROI dari bounding box dengan konteks tambahan berbentuk persegi (tanpa distorsi rasio).

    Menggunakan refleksi/fill hitam hanya jika koordinat keluar batas gambar.
    """
    img_rgb = image.convert("RGB")
    w, h = img_rgb.size
    xmin, ymin, xmax, ymax = bbox

    bw = max(1, xmax - xmin)
    bh = max(1, ymax - ymin)
    side = max(bw, bh)
    pad = max(min_pad, int(side * pad_ratio))
    crop_side = side + 2 * pad

    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0

    left = int(round(cx - crop_side / 2.0))
    top = int(round(cy - crop_side / 2.0))
    right = left + crop_side
    bottom = top + crop_side

    canvas = Image.new("RGB", (crop_side, crop_side), color=fill_color)

    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(w, right)
    src_bottom = min(h, bottom)

    if src_right > src_left and src_bottom > src_top:
        patch = img_rgb.crop((src_left, src_top, src_right, src_bottom))
        dst_left = src_left - left
        dst_top = src_top - top
        canvas.paste(patch, (dst_left, dst_top))

    return canvas


def preprocess_for_model(
    image: Image.Image,
    img_size: Tuple[int, int] = (224, 224),
    preprocess_mode: str = "resnet_caffe",
) -> np.ndarray:
    """Siapkan 1 gambar PIL menjadi batch tensor float32 (1, H, W, 3) sesuai model.

    Args:
        image: Gambar PIL input.
        img_size: Ukuran target (height, width) sesuai training.
        preprocess_mode:
            - "resnet_caffe": RGB -> BGR lalu dikurangi mean ImageNet [103.939, 116.779, 123.68]
              (identik dengan `tensorflow.keras.applications.resnet.preprocess_input`).
            - "mobilenet_v2": Skalakan piksel [0, 255] ke [-1, 1] via `(arr / 127.5) - 1.0`
              (identik dengan `tensorflow.keras.applications.mobilenet_v2.preprocess_input`).
            - "rescale_01": Normalisasi piksel [0, 1] (identik dengan `Rescaling(1./255)`).
            - "raw_255": Float32 rentang [0, 255] (dipakai bila layer normalisasi ada di dalam model).
    """
    target_w, target_h = img_size[1], img_size[0]
    resized = image.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)

    if preprocess_mode == "resnet_caffe":
        # RGB -> BGR dan kurangi ImageNet mean (identik dengan keras.applications.resnet.preprocess_input)
        arr = arr[..., ::-1].copy()
        arr[..., 0] -= 103.939
        arr[..., 1] -= 116.779
        arr[..., 2] -= 123.68
    elif preprocess_mode == "mobilenet_v2":
        # Identik dengan keras.applications.mobilenet_v2.preprocess_input
        arr = (arr / 127.5) - 1.0
    elif preprocess_mode == "rescale_01":
        arr = arr / 255.0
    elif preprocess_mode == "raw_255":
        pass
    else:
        raise ValueError(f"Mode preprocessing tidak dikenali: {preprocess_mode}")

    return np.expand_dims(arr, axis=0)


def draw_roi_overlay(
    image: Image.Image,
    bbox: Tuple[int, int, int, int],
    label: str = "ROI",
    color: str = "#00E676",
    width: int = 4,
) -> Image.Image:
    """Gambar kotak ROI pada salinan gambar PCB untuk visualisasi."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    text_y = max(0, y1 - 24)
    draw.rectangle([x1, text_y, x1 + max(80, len(label) * 9), text_y + 22], fill=color)
    draw.text((x1 + 5, text_y + 4), label, fill="#000000")
    return canvas


def get_top_predictions(
    probs: np.ndarray,
    class_names: List[str],
    top_k: int = 3,
) -> List[Dict[str, object]]:
    """Urutkan probabilitas prediksi dari tertinggi ke terendah."""
    flat = np.asarray(probs, dtype=np.float64).ravel()
    indices = np.argsort(flat)[::-1][:top_k]
    return [
        {
            "class_key": class_names[int(i)],
            "class_label": display_class_name(class_names[int(i)]),
            "probability": float(flat[int(i)]),
        }
        for i in indices
    ]
