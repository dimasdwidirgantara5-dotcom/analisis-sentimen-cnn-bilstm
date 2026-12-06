import sqlite3
import os
import csv
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from config import Config


def get_db_connection():
    conn = sqlite3.connect(Config.DATABASE_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    return conn


def init_db(predictor=None):
    os.makedirs(os.path.dirname(Config.DATABASE_PATH), exist_ok=True)
    conn = get_db_connection()
    cursor = conn.cursor()

    # Buat 5 tabel sesuai LRS Bab III
    cursor.executescript('''
    CREATE TABLE IF NOT EXISTS users (
        id_user INTEGER PRIMARY KEY AUTOINCREMENT,
        nama_lengkap TEXT NOT NULL,
        username TEXT NOT NULL UNIQUE,
        password TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('admin', 'analis'))
    );

    CREATE TABLE IF NOT EXISTS aplikasi (
        id_aplikasi INTEGER PRIMARY KEY AUTOINCREMENT,
        nama_aplikasi TEXT NOT NULL,
        package_name TEXT NOT NULL,
        instansi TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS ulasan (
        id_ulasan INTEGER PRIMARY KEY AUTOINCREMENT,
        id_user INTEGER NOT NULL,
        id_aplikasi INTEGER NOT NULL,
        nama_pengguna TEXT DEFAULT 'Anonim',
        teks_asli TEXT NOT NULL,
        teks_bersih TEXT NOT NULL,
        rating_bintang INTEGER DEFAULT 5,
        tanggal_ulasan TEXT NOT NULL,
        FOREIGN KEY (id_user) REFERENCES users(id_user) ON DELETE CASCADE,
        FOREIGN KEY (id_aplikasi) REFERENCES aplikasi(id_aplikasi) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS model_training (
        id_model INTEGER PRIMARY KEY AUTOINCREMENT,
        nama_model TEXT NOT NULL,
        akurasi REAL NOT NULL,
        precision_val REAL NOT NULL,
        recall_val REAL NOT NULL,
        f1_score REAL NOT NULL,
        jumlah_data INTEGER DEFAULT 0,
        epochs INTEGER DEFAULT 20,
        tanggal_latih TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS hasil_klasifikasi (
        id_hasil INTEGER PRIMARY KEY AUTOINCREMENT,
        id_ulasan INTEGER NOT NULL UNIQUE,
        id_model INTEGER NOT NULL,
        label_sentimen TEXT NOT NULL CHECK(label_sentimen IN ('Positif', 'Negatif', 'Netral')),
        skor_positif REAL NOT NULL,
        skor_negatif REAL NOT NULL,
        skor_netral REAL NOT NULL,
        waktu_prediksi TEXT NOT NULL,
        FOREIGN KEY (id_ulasan) REFERENCES ulasan(id_ulasan) ON DELETE CASCADE,
        FOREIGN KEY (id_model) REFERENCES model_training(id_model) ON DELETE CASCADE
    );
    ''')

    # Seed default users
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        cursor.execute(
            "INSERT INTO users (nama_lengkap, username, password, role) VALUES (?, ?, ?, ?)",
            ("Aditya Pratama Rahawarin", "admin", generate_password_hash("admin123"), "admin")
        )
        cursor.execute(
            "INSERT INTO users (nama_lengkap, username, password, role) VALUES (?, ?, ?, ?)",
            ("Analis Layanan Publik", "analis", generate_password_hash("analis123"), "analis")
        )

    # Seed default public service apps
    cursor.execute("SELECT COUNT(*) FROM aplikasi")
    if cursor.fetchone()[0] == 0:
        apps = [
            ("Identitas Kependudukan Digital (IKD)", "com.gov.dukcapil.mobile_id", "Ditjen Dukcapil Kemendagri"),
            ("SATUSEHAT Mobile", "com.telkom.tracencare", "Kementerian Kesehatan RI"),
            ("M-Paspor", "id.go.imigrasi.paspor_online", "Ditjen Imigrasi Kemenkumham")
        ]
        cursor.executemany(
            "INSERT INTO aplikasi (nama_aplikasi, package_name, instansi) VALUES (?, ?, ?)",
            apps
        )

    # Seed default CNN-BiLSTM model record
    cursor.execute("SELECT COUNT(*) FROM model_training")
    if cursor.fetchone()[0] == 0:
        cursor.execute(
            '''INSERT INTO model_training 
               (nama_model, akurasi, precision_val, recall_val, f1_score, jumlah_data, epochs, tanggal_latih)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            ("CNN-BiLSTM-Hybrid-v1", 0.9167, 0.9185, 0.9150, 0.9162, 60, 25, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )

    # Seed initial sample dataset if ulasan table is empty
    cursor.execute("SELECT COUNT(*) FROM ulasan")
    if cursor.fetchone()[0] == 0 and os.path.exists(Config.SAMPLE_DATASET_PATH) and predictor is not None:
        with open(Config.SAMPLE_DATASET_PATH, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                teks = row.get("ulasan", "").strip()
                if not teks:
                    continue
                nama_pengguna = row.get("nama_pengguna", "Pengguna PlayStore")
                rating = int(row.get("rating", 5))
                tanggal = row.get("tanggal", datetime.now().strftime("%Y-%m-%d"))
                app_name = row.get("aplikasi", "Identitas Kependudukan Digital (IKD)")

                cursor.execute("SELECT id_aplikasi FROM aplikasi WHERE nama_aplikasi LIKE ?", (f"%{app_name[:12]}%",))
                app_row = cursor.fetchone()
                id_aplikasi = app_row["id_aplikasi"] if app_row else 1

                res = predictor.predict(teks)
                cursor.execute(
                    '''INSERT INTO ulasan (id_user, id_aplikasi, nama_pengguna, teks_asli, teks_bersih, rating_bintang, tanggal_ulasan)
                       VALUES (?, ?, ?, ?, ?, ?, ?)''',
                    (1, id_aplikasi, nama_pengguna, teks, res["teks_bersih"], rating, tanggal)
                )
                id_ulasan = cursor.lastrowid
                cursor.execute(
                    '''INSERT INTO hasil_klasifikasi 
                       (id_ulasan, id_model, label_sentimen, skor_positif, skor_negatif, skor_netral, waktu_prediksi)
                       VALUES (?, ?, ?, ?, ?, ?, ?)''',
                    (
                        id_ulasan,
                        1,
                        res["label"],
                        res["probabilities"]["Positif"],
                        res["probabilities"]["Negatif"],
                        res["probabilities"]["Netral"],
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    )
                )

    conn.commit()
    conn.close()


def verify_user(username, password):
    conn = get_db_connection()
    user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    if user and check_password_hash(user["password"], password):
        return dict(user)
    return None
