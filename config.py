import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "unpam-skripsi-cnn-bilstm-2026-secret")
    DATABASE_PATH = os.path.join(BASE_DIR, "database", "sentimen_layanan.db")
    MYSQL_SCHEMA_PATH = os.path.join(BASE_DIR, "database", "schema_mysql.sql")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    SAMPLE_DATASET_PATH = os.path.join(DATA_DIR, "sample_ulasan_layanan_publik.csv")
    NORMALIZATION_DICT_PATH = os.path.join(DATA_DIR, "kamus_normalisasi.json")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    MODEL_H5_PATH = os.path.join(MODELS_DIR, "model_cnn_bilstm.h5")
    TOKENIZER_PATH = os.path.join(MODELS_DIR, "tokenizer.pkl")
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    MAX_SEQUENCE_LENGTH = 50
    EMBEDDING_DIM = 100
