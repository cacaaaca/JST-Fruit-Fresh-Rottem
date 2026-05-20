import streamlit as st
import pickle
import cv2
import numpy as np
import os
from skimage.feature import local_binary_pattern

# ==========================================
# 1. FUNGSI LOAD MODEL & DEPLOYMENT UTILITY
# ==========================================
@st.cache_resource
def load_model_app(model_path="model_jst_fruit (1).pkl"):
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    absolute_path = os.path.join(current_dir, model_path)
    
    try:
        with open(absolute_path, "rb") as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error(f"Gagal memuat model. Pastikan file '{model_path}' sudah di-upload dan berada di folder yang sama dengan app.py.")
        return None

def feedforward_app(X, W1, b1, W2, b2, W3, b3):
    # Layer 1 (ReLU)
    z1 = np.dot(X, W1) + b1
    a1 = np.maximum(0, z1)
    
    # Layer 2 (ReLU)
    z2 = np.dot(a1, W2) + b2
    a2 = np.maximum(0, z2)
    
    # Layer 3 (Softmax untuk Multiclass)
    z3 = np.dot(a2, W3) + b3
    x_shifted = z3 - np.max(z3, axis=1, keepdims=True)
    e = np.exp(x_shifted)
    a3 = e / np.sum(e, axis=1, keepdims=True)
    
    return a3

# ==========================================
# 2. FUNGSI EKSTRAKSI FITUR (49 DIMENSI)
# ==========================================
def extract_features_app(img, small_width=20, small_height=30):
    h, w = img.shape[:2]
    
    # Gambar kecil: flatten grayscale langsung
    if w <= small_width and h <= small_height:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return (gray.astype(np.float32) / 255.0).flatten()
    
    # Gambar normal: Ekstraksi Fitur Komplit (Sesuai Notebook Colab)
    img_resized = cv2.resize(img, (100, 100))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    
    # A. Hu Moments (Bentuk)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    moments   = cv2.moments(thresh)
    hu = cv2.HuMoments(moments).flatten()
    hu = np.array([-np.sign(v) * np.log10(abs(v) + 1e-10) for v in hu], dtype=np.float32)
    
    # B. Warna (Hue, Saturation, Value)
    hue_mean = np.array([np.mean(h_ch)], dtype=np.float32)
    hue_std  = np.array([np.std(h_ch)],  dtype=np.float32)
    hist_hue = cv2.calcHist([h_ch], [0], None, [8], [0, 180]).flatten()
    hist_hue = (hist_hue / (np.sum(hist_hue) + 1e-10)).astype(np.float32)
    sv_mean  = np.array([np.mean(s_ch), np.mean(v_ch)], dtype=np.float32)
    
    # C. Tekstur (LBP - Local Binary Pattern)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    lbp_hist = lbp_hist.astype(np.float32)
    
    # D. Fitur Statistik Tambahan
    edges        = cv2.Canny(gray, 100, 200)
    edge_density = np.array([np.sum(edges > 0) / edges.size], dtype=np.float32)
    lap_var      = np.array([cv2.Laplacian(gray, cv2.CV_64F).var()], dtype=np.float32)
    
    gray_hist    = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    gray_hist    = (gray_hist / (np.sum(gray_hist) + 1e-10)).astype(np.float32)
    p            = gray_hist + 1e-10
    entropy      = np.array([-np.sum(p * np.log2(p))], dtype=np.float32)
    contrast     = np.array([np.std(gray)], dtype=np.float32)
    
    # Satukan menjadi 49 Fitur
    return np.concatenate([
        hu, hue_mean, hue_std, hist_hue, sv_mean,
        lbp_hist, gray_hist, edge_density, lap_var, entropy, contrast
    ]).astype(np.float32)

# ==========================================
# 3. INTERMUKA UTAMA (STREAMLIT UI)
# ==========================================
st.set_page_config(page_title="Klasifikasi Buah JST", page_icon="🍎", layout="centered")

st.title("🍎 Klasifikasi Kualitas Buah JST")
st.write("Ambil foto atau upload gambar buah (Apel, Pisang, Jeruk) untuk mendeteksi kesegarannya secara real-time.")

# Load Jalur Otak JST (Menyesuaikan dengan nama file model terbaru Anda)
model = load_model_app(model_path="model_jst_fruit (1).pkl")

if model is not None:
    # Sidebar Informasi Arsitektur
    st.sidebar.header("📋 Detail Arsitektur JST:")
    st.sidebar.success("Model JST Berhasil Dimuat!")
    st.sidebar.write(f"- **Fitur Input:** {model['input_size']}")
    st.sidebar.write(f"- **Struktur Layer:** {model['input_size']} ➔ {model['hidden_size1']} ➔ {model['hidden_size2']} ➔ {model['output_size']}")
    st.sidebar.write("- **Fungsi Aktivasi:** ReLU & Softmax")
    
    # Pilihan Input Gambar
    input_type = st.radio("Pilih Metode Input Gambar:", ("📸 Gunakan Kamera Perangkat", "📁 Unggah File Gambar"))
    
    img_file = None
    if input_type == "📸 Gunakan Kamera Perangkat":
        img_file = st.camera_input("Arahkan buah ke kamera")
    else:
        img_file = st.file_uploader("Pilih file gambar (jpg/png)...", type=["jpg", "jpeg", "png"])
        
    if img_file is not None:
        # Konversi file gambar streamlit ke format OpenCV (BGR)
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, 1)
        
        # Tampilkan Gambar Preview (Khusus untuk File Uploader)
        if input_type == "📁 Unggah File Gambar":
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Gambar yang Diunggah", use_container_width=True)
            
        with st.spinner("JST sedang mengekstrak ciri dan menganalisis objek..."):
            try:
                # 🌟 BARIS BARU: Ubah format OpenCV (BGR) ke format asal training (RGB)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                
                # 1. Ekstraksi Fitur dari Gambar Baru (Ganti img_bgr menjadi img_rgb)
                fitur = extract_features_app(img_rgb, model["small_width"], model["small_height"])
                
                # 2. Normalisasi menggunakan Scaler bawaan dari training Colab
                fitur_scaled = model["scaler"].transform([fitur])
                
                # 3. Prediksi Feedforward Matematika JST
                probs = feedforward_app(
                    fitur_scaled, 
                    model["W1"], model["b1"], 
                    model["W2"], model["b2"], 
                    model["W3"], model["b3"]
                )
                
                idx_prediksi = int(np.argmax(probs))
                nama_kelas = model["output_names"][idx_prediksi]
                persentase_keyakinan = probs[0][idx_prediksi] * 100
                
                # ==========================================
                # 4. TAMPILKAN HASIL PREDIKSI (UI)
                # ==========================================
                st.write("---")
                st.subheader("📊 Hasil Analisis JST:")
                
                # Beri warna alert sesuai kondisi buah (Fresh = Hijau, Rotten = Merah)
                if "Fresh" in nama_kelas:
                    st.success(f"**HASIL DETEKSI: {nama_kelas.upper()}**")
                else:
                    st.error(f"**HASIL DETEKSI: {nama_kelas.upper()}**")
                    
                st.metric(label="Tingkat Keyakinan Model", value=f"{persentase_keyakinan:.2f} %")
                
                # Tampilkan visualisasi Probabilitas untuk Semua Kelas
                with st.expander("Lihat Detail Probabilitas Semua Kelas"):
                    for i, kelas in enumerate(model["output_names"]):
                        st.write(f"- {kelas}: {probs[0][i]*100:.2f}%")
                        st.progress(float(probs[0][i]))
                        
            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses gambar: {str(e)}")