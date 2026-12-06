# Sistem Analisis Sentimen Berbasis Web pada Ulasan Aplikasi Layanan Masyarakat di Google Play Store Menggunakan Algoritma CNN-BiLSTM

**Penyusun:** Aditya Pratama Rahawarin (NIM: 241011402075)  
**Program Studi:** Teknik Informatika — Fakultas Ilmu Komputer, Universitas Pamulang  

---

## 1. Struktur Folder Proyek

```text
Aplikasi_Analisis_Sentimen_CNN_BiLSTM/
├── app.py                     # Server Backend Utama (Flask Web & REST API)
├── config.py                  # Konfigurasi Aplikasi, Path Model, & Database
├── requirements.txt           # Daftar Library Python yang Dibutuhkan
├── README.md                  # Panduan Instalasi & Menjalankan Aplikasi
├── database/
│   ├── db_helper.py           # Inisialisasi & Query Database (SQLite Auto-Ready)
│   └── schema_mysql.sql       # Skema SQL MySQL (5 Tabel Sesuai ERD & LRS Bab III)
├── ml_engine/
│   ├── preprocessor.py        # Modul Text Preprocessing Bahasa Indonesia
│   ├── train_model.py         # Script Pelatihan Model Hibrida CNN-BiLSTM (Keras)
│   ├── predictor.py           # Mesin Inferensi Prediksi Sentimen (H5 + Fallback)
│   └── scraper.py             # Script Web Scraping Ulasan Google Play Store
├── data/
│   ├── kamus_normalisasi.json # Kamus Normalisasi Kata Tidak Baku Bahasa Indonesia
│   └── sample_ulasan_layanan_publik.csv # Dataset Sampel Ulasan Layanan Publik
├── models/                    # Folder Penyimpanan Model Terlatih (.h5 & tokenizer.pkl)
├── templates/                 # Frontend HTML5 + Tailwind CSS + Chart.js
│   ├── base.html
│   ├── login.html
│   ├── dashboard.html
│   ├── klasifikasi.html
│   ├── data_ulasan.html
│   ├── aplikasi.html
│   └── evaluasi.html
└── static/
    ├── css/style.css
    └── js/app.js
```

---

## 2. Cara Instalasi & Menjalankan Aplikasi

### Langkah 1: Buka Folder di Visual Studio Code / Terminal
```bash
cd Aplikasi_Analisis_Sentimen_CNN_BiLSTM
```

### Langkah 2: Buat dan Aktifkan Virtual Environment (Opsional namun Disarankan)
**Windows (PowerShell/CMD):**
```bash
python -m venv venv
venv\Scripts\activate
```
**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Langkah 3: Install Dependensi
Untuk menjalankan aplikasi web secara langsung (ringan & cepat):
```bash
pip install Flask Werkzeug pandas numpy scikit-learn Sastrawi google-play-scraper
```
*(Opsional: Install `tensorflow` jika ingin melatih ulang model `.h5` secara lokal menggunakan `python ml_engine/train_model.py`)*:
```bash
pip install tensorflow
```

### Langkah 4: Jalankan Server Web
```bash
python app.py
```
Buka browser dan akses alamat: **`http://127.0.0.1:5000`**

---

## 3. Akun Login Default
* **Admin:** Username `admin` | Password `admin123`
* **Analis:** Username `analis` | Password `analis123`

---

## 4. Melatih Model CNN-BiLSTM & Scraping Data Baru
1. **Scraping Ulasan Google Play Store:**
   ```bash
   python ml_engine/scraper.py --app_id com.gov.dukcapil.mobile_id --count 500
   ```
2. **Melatih Model Hibrida CNN-BiLSTM:**
   ```bash
   python ml_engine/train_model.py
   ```
   Script ini akan menghasilkan `models/model_cnn_bilstm.h5`, `models/tokenizer.pkl`, dan menyimpan riwayat metrik evaluasi (*Accuracy, Precision, Recall, F1-Score*) ke dalam database.
