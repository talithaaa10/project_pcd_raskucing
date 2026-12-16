import os
import time
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# Dukungan opsional untuk foto format HEIC (iPhone)
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass


# ============================================================
# 1. KONFIGURASI & DATA RAS KUCING (SESUAI NOTEBOOK)
# ============================================================
NAMA_FILE_MODEL = "model_kucing.tflite"
NAMA_FILE_LABEL = "labels_kucing.txt"
IMG_SIZE = (224, 224)
BATAS_KEYAKINAN = 0.55

# Urutan kunci sama dengan indeks kelas pada labels_kucing.txt (0 s/d 4)
INFO_RAS_KUCING = {
    "Bengal": {
        "nama_lengkap": "Kucing Bengal",
        "jumlah_data": 2477,
        "ciri_fisik": "Tubuh ramping dan berotot dengan corak tutul atau marmer seperti macan tutul.",
        "karakter": "Sangat aktif, cerdas, suka memanjat, dan sering tertarik bermain air.",
        "perawatan": "Sediakan tempat bermain/panjatan, ajak bermain tiap hari, dan sikat bulu seminggu sekali.",
        "kesehatan": "Perlu pemeriksaan rutin kesehatan jantung dan mata.",
    },
    "British Shorthair": {
        "nama_lengkap": "Kucing British Shorthair",
        "jumlah_data": 567,
        "ciri_fisik": "Tubuh bulat berisi, pipi tembem, mata bulat besar, dan bulu pendek tebal halus.",
        "karakter": "Tenang, santai, mandiri, dan ramah di dalam rumah.",
        "perawatan": "Atur porsi makan agar tidak obesitas dan sisir bulu 2–3 kali seminggu.",
        "kesehatan": "Jaga berat badan ideal serta kebersihan gigi dan gusi.",
    },
    "Domestic Short Hair": {
        "nama_lengkap": "Kucing Domestik (Domestic Short Hair)",
        "jumlah_data": 53027,
        "ciri_fisik": "Tubuh proporsional dan lincah dengan bulu pendek serta beragam warna (tabby, oranye, calico, dll.).",
        "karakter": "Mudah beradaptasi, pintar, mandiri, dan berdaya tahan kuat.",
        "perawatan": "Mudah dirawat: sisir seminggu sekali, beri pakan bergizi, serta vaksin dan obat cacing rutin.",
        "kesehatan": "Umumnya kuat; pastikan vaksinasi rutin dan bebas kutu.",
    },
    "Persian": {
        "nama_lengkap": "Kucing Persia (Persian)",
        "jumlah_data": 4018,
        "ciri_fisik": "Wajah bulat datar, hidung pesek, mata bulat besar, serta bulu panjang dan lebat.",
        "karakter": "Kalem, manja, lembut, dan menyukai suasana tenang serta sejuk.",
        "perawatan": "Sisir bulu setiap hari agar tidak kusut, bersihkan area mata rutin, dan pelihara di dalam rumah.",
        "kesehatan": "Jaga kebersihan kulit dari jamur serta perhatikan pernapasan dan ginjal.",
    },
    "Turkish Angora": {
        "nama_lengkap": "Kucing Angora Turki (Turkish Angora)",
        "jumlah_data": 750,
        "ciri_fisik": "Tubuh ramping dan anggun dengan bulu sedang-panjang halus seperti sutra.",
        "karakter": "Aktif, cerdas, lincah, dan senang bermain bersama pemilik.",
        "perawatan": "Sisir bulu 2–3 kali seminggu, sediakan mainan, dan jaga kebersihan telinga serta mata.",
        "kesehatan": "Perhatikan kesehatan pendengaran (terutama bulu putih mata biru) dan jantung.",
    },
}


def muat_label() -> list[str]:
    """Muat daftar kelas dari labels_kucing.txt hasil notebook, dengan fallback default."""
    folder_app = os.path.dirname(os.path.abspath(__file__))
    path_label = os.path.join(folder_app, NAMA_FILE_LABEL)

    if os.path.exists(path_label):
        with open(path_label, "r", encoding="utf-8") as file:
            daftar = [baris.strip() for baris in file if baris.strip()]
        if daftar:
            return daftar

    return list(INFO_RAS_KUCING.keys())


DAFTAR_RAS = muat_label()


# ============================================================
# 2. FUNGSI INTI AI (MODEL, PREPROCESSING, PREDIKSI)
# ============================================================
def _buat_interpreter(path_model: str):
    """Coba muat interpreter TFLite dari pustaka yang tersedia."""
    try:
        import tensorflow as tf

        return tf.lite.Interpreter(model_path=path_model)
    except Exception:
        pass

    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter(model_path=path_model)
    except Exception:
        pass

    try:
        from tflite_runtime.interpreter import Interpreter

        return Interpreter(model_path=path_model)
    except Exception:
        pass

    return None


@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def muat_model():
    """Muat file model TFLite sekali saja lalu simpan di cache Streamlit."""
    folder_app = os.path.dirname(os.path.abspath(__file__))
    path_model = os.path.join(folder_app, NAMA_FILE_MODEL)

    if not os.path.exists(path_model):
        return None

    interpreter = _buat_interpreter(path_model)
    if interpreter is None:
        return None

    interpreter.allocate_tensors()
    return interpreter


def baca_gambar(file_foto) -> Image.Image:
    """Buka file foto, perbaiki orientasi EXIF, dan ubah ke format RGB."""
    gambar = Image.open(file_foto)
    return ImageOps.exif_transpose(gambar).convert("RGB")


def preprocess_gambar(gambar_rgb: Image.Image):
    """Resize ke 224x224 dan normalisasi piksel ke -1 s/d 1 (setara preprocess_input MobileNetV2)."""
    gambar_224 = gambar_rgb.resize(IMG_SIZE)
    # Rumus ini setara secara matematis dengan tf.keras.applications.mobilenet_v2.preprocess_input
    array_normal = (np.asarray(gambar_224, dtype=np.float32) / 127.5) - 1.0
    input_tensor = np.expand_dims(array_normal, axis=0)
    return gambar_224, input_tensor


def prediksi_ras(input_tensor: np.ndarray):
    """Jalankan inferensi TFLite dan kembalikan daftar (ras, skor) terurut serta waktu proses."""
    interpreter = muat_model()
    if interpreter is None:
        raise FileNotFoundError(
            f"Model '{NAMA_FILE_MODEL}' tidak dapat dimuat. Pastikan file model ada dan "
            "paket 'tensorflow', 'ai-edge-litert', atau 'tflite-runtime' terpasang."
        )

    mulai = time.perf_counter()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    interpreter.set_tensor(input_detail["index"], input_tensor.astype(input_detail["dtype"]))
    interpreter.invoke()
    skor_output = interpreter.get_tensor(output_detail["index"])[0]
    waktu_ms = (time.perf_counter() - mulai) * 1000.0

    hasil = [(DAFTAR_RAS[i], float(skor_output[i])) for i in range(len(DAFTAR_RAS))]
    hasil.sort(key=lambda item: item[1], reverse=True)
    return hasil, waktu_ms


# ============================================================
# 3. FUNGSI TAMPILAN (UI STREAMLIT)
# ============================================================
def tampilkan_info_ras(info: dict):
    """Tampilkan ringkasan ciri fisik, karakter, perawatan, dan kesehatan ras kucing."""
    st.write(f"- **Ciri Fisik:** {info['ciri_fisik']}")
    st.write(f"- **Karakter:** {info['karakter']}")
    st.write(f"- **Perawatan:** {info['perawatan']}")
    st.write(f"- **Kesehatan:** {info['kesehatan']}")


def tampilkan_sidebar():
    """Tampilkan ringkasan model dan daftar kelas di sidebar."""
    with st.sidebar:
        st.title("Identifikasi Ras Kucing", anchor=False)
        st.caption("Model: MobileNetV2 TFLite (float16, 224 × 224 RGB)")
        st.metric("Akurasi Validasi", "94,08%")
        st.metric("Akurasi Pengujian", "94,20%")
        st.metric("Loss Pengujian", "0,2385")
        st.markdown("**5 Kelas Ras:**")
        for idx, ras in enumerate(DAFTAR_RAS):
            st.write(f"`{idx}` — {ras}")


def tampilkan_tab_scan():
    """Tampilkan tab input foto kucing dan hasil prediksi ras."""
    kol_kiri, kol_kanan = st.columns([1, 1.2], gap="large")
    gambar_rgb = None
    nama_file = ""
    tombol_prediksi = False

    with kol_kiri:
        st.subheader("1. Pilih Foto Kucing", anchor=False)
        cara_input = st.radio(
            "Sumber Foto:",
            ["Pilih File / Galeri", "Kamera Langsung"],
            horizontal=True,
        )

        if cara_input == "Pilih File / Galeri":
            file_foto = st.file_uploader("Upload foto (JPG, PNG, WEBP, HEIC)", type=None)
        else:
            file_foto = st.camera_input("Ambil foto kucing")

        if file_foto is not None:
            nama_file = getattr(file_foto, "name", "foto_kamera.jpg") or "foto_kamera.jpg"
            try:
                gambar_rgb = baca_gambar(file_foto)
            except Exception as e:
                st.error(f"Foto tidak bisa dibaca: {e}")
                gambar_rgb = None

        if gambar_rgb is not None:
            lebar, tinggi = gambar_rgb.size
            st.info(
                f"**File:** {nama_file} | **Ukuran:** {file_foto.size / 1024:.1f} KB | "
                f"**Resolusi:** {lebar} × {tinggi} px"
            )
            tombol_prediksi = st.button("Identifikasi Foto Ini", type="primary")
            st.image(gambar_rgb, caption=nama_file, width=280)

    with kol_kanan:
        st.subheader("2. Hasil Identifikasi", anchor=False)

        if gambar_rgb is None:
            st.info("Silakan pilih atau ambil foto kucing di sebelah kiri terlebih dahulu.")
            return

        if not tombol_prediksi:
            st.warning("Klik tombol **Identifikasi Foto Ini** untuk mulai memprediksi.")
            return

        try:
            with st.spinner("Sedang menganalisis foto..."):
                gambar_224, input_tensor = preprocess_gambar(gambar_rgb)
                hasil_urut, waktu_ms = prediksi_ras(input_tensor)
        except Exception as e:
            st.error(str(e))
            return

        ras_teratas, skor_teratas = hasil_urut[0]
        detail = INFO_RAS_KUCING.get(
            ras_teratas,
            {
                "nama_lengkap": ras_teratas,
                "ciri_fisik": "-",
                "karakter": "-",
                "perawatan": "-",
                "kesehatan": "-",
            },
        )

        with st.container(border=True):
            st.success(f"Hasil Prediksi: **{detail['nama_lengkap']}**")
            k1, k2 = st.columns(2)
            k1.metric("Tingkat Keyakinan", f"{skor_teratas * 100:.2f}%")
            k2.metric("Waktu Proses", f"{waktu_ms:.0f} ms")
            st.caption(f"File: {nama_file}")

        if skor_teratas < BATAS_KEYAKINAN:
            st.warning("Keyakinan di bawah 55%. Gunakan foto kucing yang lebih jelas dan cukup cahaya.")

        st.markdown("**Probabilitas 5 Ras Kucing:**")
        for nama_ras, skor in hasil_urut:
            st.progress(
                min(max(skor, 0.0), 1.0),
                text=f"{nama_ras}: {skor * 100:.2f}%",
            )

        with st.container(border=True):
            st.markdown(f"**Informasi & Perawatan — {detail['nama_lengkap']}**")
            tampilkan_info_ras(detail)

        with st.expander("Detail Input Gambar (224 × 224 RGB)"):
            st.caption("Pipeline notebook: RGB → Resize 224×224 → Normalisasi MobileNetV2 (-1 s/d 1)")
            st.image(gambar_224, caption="Input 224 × 224 px", width=200)
            st.code(
                f"Ukuran Asli : {gambar_rgb.size[0]} x {gambar_rgb.size[1]} px\n"
                f"Shape Tensor: {input_tensor.shape}\n"
                f"Min / Max   : {input_tensor.min():.2f} / {input_tensor.max():.2f}"
            )


def tampilkan_tab_ensiklopedia():
    """Tampilkan katalog informasi 5 ras kucing."""
    st.subheader("Ensiklopedia 5 Ras Kucing", anchor=False)
    kol_katalog = st.columns(2)

    for idx, nama_ras in enumerate(DAFTAR_RAS):
        info = INFO_RAS_KUCING.get(nama_ras)
        if info is None:
            continue
        with kol_katalog[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{info['nama_lengkap']}**")
                st.caption(f"Jumlah data: {info['jumlah_data']:,} citra")
                tampilkan_info_ras(info)


def tampilkan_tab_ringkasan():
    """Tampilkan ringkasan dataset, preprocessing, arsitektur, dan evaluasi sesuai notebook."""
    st.subheader("Ringkasan & Evaluasi Model (tubes_pcd.ipynb)", anchor=False)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Citra Awal", "126.607", "67 kelas, 0 rusak")
    m2.metric("Data Terpilih (5 Kelas)", "60.839")
    m3.metric("Akurasi Validasi", "94,08%", "Loss 0,2416")
    m4.metric("Akurasi Pengujian", "94,20%", "Loss 0,2385")

    st.markdown("**1. Pemilihan Data & Data Issue (Bagian A & C)**")
    jumlah_per_ras = [INFO_RAS_KUCING[ras]["jumlah_data"] for ras in DAFTAR_RAS]
    total_terpilih = sum(jumlah_per_ras)
    st.dataframe(
        {
            "Nomor Kelas": list(range(len(DAFTAR_RAS))),
            "Nama Ras Kucing": DAFTAR_RAS,
            "Jumlah Citra": jumlah_per_ras,
            "Persentase": [f"{jumlah / total_terpilih * 100:.2f}%" for jumlah in jumlah_per_ras],
        },
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "Sumber dataset: `ma7555/cat-breeds-dataset` (126.607 citra valid, 0 citra rusak). "
        "Dipilih maksimal 5 kelas dengan syarat `MIN_GAMBAR = 100`. Isu ketidakseimbangan kelas: "
        "`Domestic Short Hair` mendominasi 53.027 citra (87,16%)."
    )

    st.markdown("**2. Preprocessing, Augmentasi & Pembagian Dataset (Bagian B)**")
    st.dataframe(
        {
            "Bagian": ["Data Training (80%)", "Data Validation (10%)", "Data Testing (10%)"],
            "Jumlah Citra": ["48.671 citra", "6.084 citra", "6.084 citra"],
        },
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Pembagian menggunakan `train_test_split(..., random_state=42, stratify)`. "
        "Preprocessing: `RGB`, `Resize (224, 224)`, `preprocess_input` MobileNetV2 (`-1` s/d `1`), `BATCH_SIZE = 16`. "
        "Augmentasi: `RandomFlip('horizontal')`, `RandomRotation(0.05)`, `RandomZoom(0.1)`."
    )

    st.markdown("**3. Arsitektur MobileNetV2 & Konfigurasi Pelatihan**")
    st.dataframe(
        {
            "Lapisan": [
                "Input",
                "data_augmentation (Sequential)",
                "mobilenetv2_1.00_224 (ImageNet, Frozen)",
                "global_average_pooling2d",
                "dense (128, ReLU, L2=0.001)",
                "dropout (0.4)",
                "dense_1 (5, Softmax)",
            ],
            "Output Shape": [
                "(224, 224, 3)",
                "(224, 224, 3)",
                "(7, 7, 1280)",
                "(1280)",
                "(128)",
                "(128)",
                "(5)",
            ],
            "Parameter": ["0", "0", "2.257.984", "0", "163.968", "0", "645"],
        },
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Total parameter: `2.422.597` (Trainable: `164.613`, Non-trainable: `2.257.984`). "
        "Optimizer: `Adam (lr=0.0001)`, Loss: `sparse_categorical_crossentropy`, "
        "Callbacks: `EarlyStopping (patience=3)`, `ReduceLROnPlateau (factor=0.2, patience=2)`, `ModelCheckpoint`, "
        "lalu diekspor ke `TFLite (float16)` (`model_kucing.tflite` & `labels_kucing.txt`)."
    )

    st.markdown("**4. Riwayat Pelatihan Lengkap (10 Epoch) & Evaluasi Uji**")
    st.dataframe(
        {
            "Epoch": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Akurasi Latih": [
                "91,98%", "93,07%", "93,41%", "93,53%", "93,70%",
                "93,86%", "93,98%", "94,01%", "94,01%", "94,01%",
            ],
            "Loss Latih": [
                "0,4835", "0,3721", "0,3267", "0,3034", "0,2837",
                "0,2709", "0,2617", "0,2537", "0,2504", "0,2447",
            ],
            "Akurasi Validasi": [
                "93,69%", "93,92%", "93,69%", "94,10%", "94,00%",
                "93,92%", "94,03%", "94,05%", "93,98%", "94,08%",
            ],
            "Loss Validasi": [
                "0,3737", "0,3225", "0,3070", "0,2798", "0,2701",
                "0,2615", "0,2579", "0,2493", "0,2516", "0,2416",
            ],
        },
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Bobot terbaik dipulihkan dari Epoch 10 (`val_loss = 0,2416`). "
        "Hasil evaluasi pada 6.084 citra uji (`test_ds`): **Test Accuracy = 94,20%** (`0.941979`), **Test Loss = 0,2385** (`0.238539`)."
    )


# ============================================================
# 4. FUNGSI UTAMA
# ============================================================
def main():
    st.set_page_config(page_title="Identifikasi Ras Kucing", layout="wide")
    tampilkan_sidebar()

    st.title("Identifikasi Ras Kucing", anchor=False)
    tab_scan, tab_ensiklopedia, tab_ringkasan = st.tabs(
        ["Scan & Identifikasi", "Ensiklopedia 5 Ras", "Ringkasan Model"]
    )

    with tab_scan:
        tampilkan_tab_scan()
    with tab_ensiklopedia:
        tampilkan_tab_ensiklopedia()
    with tab_ringkasan:
        tampilkan_tab_ringkasan()


if __name__ == "__main__":
    main()
