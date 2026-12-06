import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from datetime import datetime
import pandas as pd
import streamlit as st
os.makedirs("database", exist_ok=True)
try:
    from database.db_helper import get_db_connection, init_db
except ModuleNotFoundError:
    from db_helper import get_db_connection, init_db

try:
    from ml_engine.predictor import SentimentCNNBiLSTMPredictor
except ModuleNotFoundError:
    from predictor import SentimentCNNBiLSTMPredictor

st.set_page_config(
    page_title="Analisis Sentimen CNN-BiLSTM",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_engine():
    pred = SentimentCNNBiLSTMPredictor()
    init_db(pred)
    return pred

predictor = load_engine()

st.title("Analisis Sentimen Ulasan Aplikasi Layanan Masyarakat")
st.caption(f"Algoritma Hibrida CNN-BiLSTM | Mode Engine: **{predictor.mode}**")

tab_prediksi, tab_batch, tab_dashboard, tab_evaluasi = st.tabs([
    "🔍 Klasifikasi Teks",
    "📂 Klasifikasi Batch (CSV)",
    "📈 Dashboard & Data Ulasan",
    "⚙️ Evaluasi Model"
])

# --- TAB 1: PREDIKSI TUNGGAL ---
with tab_prediksi:
    col_input, col_hasil = st.columns([1.2, 1])

    with col_input:
        nama_app = st.text_input("Nama Aplikasi Layanan Publik", value="Identitas Kependudukan Digital")
        nama_user = st.text_input("Nama Pengguna", value="Pengguna Web")
        rating = st.slider("Rating Bintang", min_value=1, max_value=5, value=5)
        ulasan = st.text_area("Masukkan Teks Ulasan Google Play Store:", height=140,
                              placeholder="Contoh: Aplikasi sangat membantu pengurusan KTP jadi lebih cepat...")
        simpan_db = st.checkbox("Simpan hasil ke database", value=True)
        tombol_prediksi = st.button("Analisis Sentimen", type="primary", use_container_width=True)

    with col_hasil:
        if tombol_prediksi:
            if not ulasan.strip():
                st.warning("Teks ulasan tidak boleh kosong.")
            else:
                hasil = predictor.predict(ulasan.strip())
                label = hasil["label"]
                probs = hasil["probabilities"]

                if label == "Positif":
                    st.success(f"### Sentimen: {label}")
                elif label == "Negatif":
                    st.error(f"### Sentimen: {label}")
                else:
                    st.info(f"### Sentimen: {label}")

                m1, m2, m3 = st.columns(3)
                m1.metric("Positif", f"{probs['Positif']}%")
                m2.metric("Negatif", f"{probs['Negatif']}%")
                m3.metric("Netral", f"{probs['Netral']}%")

                st.markdown("**Hasil Text Preprocessing:**")
                st.code(hasil["teks_bersih"] or "-", language="text")

                if simpan_db:
                    conn = get_db_connection()
                    app_row = conn.execute(
                        "SELECT id_aplikasi FROM aplikasi WHERE LOWER(nama_aplikasi) = LOWER(?)",
                        (nama_app.strip(),)
                    ).fetchone()
                    if app_row:
                        id_aplikasi = app_row["id_aplikasi"]
                    else:
                        cur = conn.cursor()
                        cur.execute(
                            "INSERT INTO aplikasi (nama_aplikasi, package_name, instansi) VALUES (?, ?, ?)",
                            (nama_app.strip(), f"playstore.{nama_app.strip().lower().replace(' ', '.')}", "Google Play Store")
                        )
                        id_aplikasi = cur.lastrowid

                    latest_model = conn.execute("SELECT id_model FROM model_training ORDER BY id_model DESC LIMIT 1").fetchone()
                    id_model = latest_model["id_model"] if latest_model else 1

                    cur = conn.cursor()
                    cur.execute(
                        """INSERT INTO ulasan (id_user, id_aplikasi, nama_pengguna, teks_asli, teks_bersih, rating_bintang, tanggal_ulasan)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (1, id_aplikasi, nama_user.strip(), ulasan.strip(), hasil["teks_bersih"], rating, datetime.now().strftime("%Y-%m-%d"))
                    )
                    id_ulasan = cur.lastrowid
                    cur.execute(
                        """INSERT INTO hasil_klasifikasi (id_ulasan, id_model, label_sentimen, skor_positif, skor_negatif, skor_netral, waktu_prediksi)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (id_ulasan, id_model, label, probs["Positif"], probs["Negatif"], probs["Netral"], datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                    )
                    conn.commit()
                    conn.close()
                    st.toast("Hasil berhasil disimpan ke database!")

# --- TAB 2: KLASIFIKASI BATCH CSV ---
with tab_batch:
    st.write("Unggah file `.csv` yang memiliki kolom `ulasan` (atau `content`, `review`, `text`, `komentar`).")
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = [str(c).strip().lower() for c in df.columns]

        kolom_ulasan = next(
            (c for c in df.columns if c in ["ulasan", "content", "review", "review_text", "text", "komentar", "comment"]),
            None
        )

        if not kolom_ulasan:
            st.error(f"Kolom teks ulasan tidak ditemukan. Kolom yang tersedia: {list(df.columns)}")
        else:
            st.write(f"Ditemukan **{len(df)}** baris data menggunakan kolom `{kolom_ulasan}`.")
            if st.button("Proses Klasifikasi CSV", type="primary"):
                hasil_list = []
                progress = st.progress(0)
                total = len(df)

                for idx, row in df.iterrows():
                    teks = str(row.get(kolom_ulasan, "")).strip()
                    if teks and teks.lower() != "nan":
                        pred = predictor.predict(teks)
                        hasil_list.append({
                            "Ulasan Asli": teks,
                            "Teks Bersih": pred["teks_bersih"],
                            "Sentimen": pred["label"],
                            "Positif (%)": pred["probabilities"]["Positif"],
                            "Negatif (%)": pred["probabilities"]["Negatif"],
                            "Netral (%)": pred["probabilities"]["Netral"],
                        })
                    progress.progress(min((idx + 1) / total, 1.0))

                df_hasil = pd.DataFrame(hasil_list)
                st.success(f"Selesai mengklasifikasikan {len(df_hasil)} ulasan!")
                st.dataframe(df_hasil, use_container_width=True)

                csv_out = df_hasil.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="⬇️ Download Hasil Klasifikasi (CSV)",
                    data=csv_out,
                    file_name=f"Hasil_Sentimen_CNN_BiLSTM_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )

# --- TAB 3: DASHBOARD & DATA ULASAN ---
with tab_dashboard:
    conn = get_db_connection()
    df_db = pd.read_sql_query("""
        SELECT u.id_ulasan, a.nama_aplikasi AS Aplikasi, u.nama_pengguna AS Pengguna,
               u.rating_bintang AS Rating, u.teks_asli AS Ulasan,
               h.label_sentimen AS Sentimen, h.skor_positif AS Positif,
               h.skor_negatif AS Negatif, h.skor_netral AS Netral, u.tanggal_ulasan AS Tanggal
        FROM ulasan u
        JOIN aplikasi a ON u.id_aplikasi = a.id_aplikasi
        JOIN hasil_klasifikasi h ON u.id_ulasan = h.id_ulasan
        ORDER BY u.id_ulasan DESC
    """, conn)
    conn.close()

    if df_db.empty:
        st.info("Belum ada data ulasan di database.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Ulasan", len(df_db))
        c2.metric("Positif", int((df_db["Sentimen"] == "Positif").sum()))
        c3.metric("Negatif", int((df_db["Sentimen"] == "Negatif").sum()))
        c4.metric("Netral", int((df_db["Sentimen"] == "Netral").sum()))

        st.bar_chart(df_db["Sentimen"].value_counts())
        st.dataframe(df_db, use_container_width=True)

# --- TAB 4: EVALUASI MODEL ---
with tab_evaluasi:
    conn = get_db_connection()
    df_models = pd.read_sql_query("SELECT * FROM model_training ORDER BY id_model DESC", conn)
    conn.close()
    st.subheader("Riwayat Pelatihan & Metrik Evaluasi CNN-BiLSTM")
    st.dataframe(df_models, use_container_width=True)
