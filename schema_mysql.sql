-- Skema Basis Data MySQL
-- Sesuai Rancangan ERD & LRS Bab III
-- Judul: Analisis Sentimen Berbasis Web pada Ulasan Aplikasi Layanan Masyarakat di Google Play Store Menggunakan Algoritma CNN-BiLSTM

CREATE DATABASE IF NOT EXISTS db_sentimen_layanan CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE db_sentimen_layanan;

-- 1. Tabel users
CREATE TABLE IF NOT EXISTS users (
    id_user INT(11) NOT NULL AUTO_INCREMENT,
    nama_lengkap VARCHAR(100) NOT NULL,
    username VARCHAR(50) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL,
    role ENUM('admin', 'analis') NOT NULL DEFAULT 'analis',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id_user)
) ENGINE=InnoDB;

-- 2. Tabel aplikasi
CREATE TABLE IF NOT EXISTS aplikasi (
    id_aplikasi INT(11) NOT NULL AUTO_INCREMENT,
    nama_aplikasi VARCHAR(100) NOT NULL,
    package_name VARCHAR(150) NOT NULL,
    instansi VARCHAR(150) NOT NULL,
    PRIMARY KEY (id_aplikasi)
) ENGINE=InnoDB;

-- 3. Tabel ulasan
CREATE TABLE IF NOT EXISTS ulasan (
    id_ulasan INT(11) NOT NULL AUTO_INCREMENT,
    id_user INT(11) NOT NULL,
    id_aplikasi INT(11) NOT NULL,
    nama_pengguna VARCHAR(100) DEFAULT 'Anonim',
    teks_asli TEXT NOT NULL,
    teks_bersih TEXT NOT NULL,
    rating_bintang TINYINT(1) DEFAULT 5,
    tanggal_ulasan DATE NOT NULL,
    PRIMARY KEY (id_ulasan),
    CONSTRAINT fk_ulasan_user FOREIGN KEY (id_user) REFERENCES users(id_user) ON DELETE CASCADE,
    CONSTRAINT fk_ulasan_aplikasi FOREIGN KEY (id_aplikasi) REFERENCES aplikasi(id_aplikasi) ON DELETE CASCADE
) ENGINE=InnoDB;

-- 4. Tabel model_training
CREATE TABLE IF NOT EXISTS model_training (
    id_model INT(11) NOT NULL AUTO_INCREMENT,
    nama_model VARCHAR(100) NOT NULL,
    akurasi FLOAT NOT NULL,
    precision_val FLOAT NOT NULL,
    recall_val FLOAT NOT NULL,
    f1_score FLOAT NOT NULL,
    jumlah_data INT(11) DEFAULT 0,
    epochs INT(11) DEFAULT 20,
    tanggal_latih DATETIME NOT NULL,
    PRIMARY KEY (id_model)
) ENGINE=InnoDB;

-- 5. Tabel hasil_klasifikasi
CREATE TABLE IF NOT EXISTS hasil_klasifikasi (
    id_hasil INT(11) NOT NULL AUTO_INCREMENT,
    id_ulasan INT(11) NOT NULL UNIQUE,
    id_model INT(11) NOT NULL,
    label_sentimen ENUM('Positif', 'Negatif', 'Netral') NOT NULL,
    skor_positif FLOAT NOT NULL,
    skor_negatif FLOAT NOT NULL,
    skor_netral FLOAT NOT NULL,
    waktu_prediksi DATETIME NOT NULL,
    PRIMARY KEY (id_hasil),
    CONSTRAINT fk_hasil_ulasan FOREIGN KEY (id_ulasan) REFERENCES ulasan(id_ulasan) ON DELETE CASCADE,
    CONSTRAINT fk_hasil_model FOREIGN KEY (id_model) REFERENCES model_training(id_model) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Data Awal Aplikasi Layanan Masyarakat
INSERT INTO aplikasi (nama_aplikasi, package_name, instansi) VALUES
('Identitas Kependudukan Digital (IKD)', 'com.gov.dukcapil.mobile_id', 'Ditjen Dukcapil Kemendagri'),
('SATUSEHAT Mobile', 'com.telkom.tracencare', 'Kementerian Kesehatan RI'),
('M-Paspor', 'id.go.imigrasi.paspor_online', 'Ditjen Imigrasi Kemenkumham');
