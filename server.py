import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Segmentasi Penyakit Tembakau UNet",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Segmentasi Penyakit Tembakau dengan UNet")
st.write("Unggah citra daun tembakau untuk mendapatkan hasil segmentasi penyakit.")

# --- 1. Memuat Model (Dilakukan hanya sekali) ---
@st.cache_resource
def load_model(path):
    """Memuat model UNet dari file .h5."""
    try:
        print('ho')
        model = tf.keras.models.load_model(path, compile=False)
        print('hi')
        return model
    except Exception as e:
        print(e)
        st.error(f"Gagal memuat model: {e}")
        return None

# Ganti dengan path ke file model Anda
MODEL_PATH = "unet_tembakau.h5"
try:
    model = load_model(MODEL_PATH)
    if model:
        st.success("Model berhasil dimuat!")
except Exception:
    st.warning(
        "Model 'unet_tembakau.h5' tidak ditemukan. Harap pastikan file berada di direktori yang sama."
    )
    model = None

# --- 2. Fungsi Prediksi ---
def predict_segmentation(image, model):
    """Memproses citra dan menjalankan prediksi segmentasi."""
    IMG_HEIGHT, IMG_WIDTH = (256, 256)
    
    # 1. Pre-processing
    original_image = image
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
    input_arr = img_resized.astype("float32") / 255.0
    input_arr = np.expand_dims(input_arr, axis=0)

    # 2. Prediksi
    prediction = model.predict(input_arr)[0] # Ambil hasil dari batch

    # 3. Post-processing (Contoh Sederhana: Thresholding)
    # Asumsi output UNet adalah mask probability, kita perlu mengaplikasikan threshold.
    # Nilai 0.5 adalah threshold umum.
    mask = (prediction > 0.5).astype(np.uint8) 
    
    # Resize mask ke ukuran asli citra untuk overlay
    mask_image = Image.fromarray((mask[:, :, 0] * 255).astype(np.uint8), mode='L')
    mask_image = mask_image.resize(original_image.shape[:2][::-1])
    
    return original_image, mask_image

# --- 3. Antarmuka Pengguna (Frontend) ---
uploaded_file = st.file_uploader(
    "Pilih citra daun tembakau (.jpg, .png)...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None and model is not None:
    # Mengubah file yang diunggah menjadi objek Image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
    st.image(image, caption="Citra Asli", use_column_width=True)
    
    st.markdown("---")
    st.subheader("⚙️ Hasil Segmentasi")
    
    # Jalankan Prediksi
    with st.spinner('Memproses citra dan menjalankan model UNet...'):
        original_img, mask_img = predict_segmentation(image, model)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(original_img, caption="Citra Asli (Diperbesar)", use_column_width=True)

    with col2:
        # Menampilkan mask segmentasi
        st.image(mask_img, caption="Masker Penyakit", use_column_width=True)
        st.success("Prediksi selesai!")
    
    st.info("Catatan: Masker Penyakit adalah output mentah dari model setelah *thresholding*. Area putih menandakan prediksi penyakit.")