import os
import sys
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from config import Config
from ml_engine.preprocessor import IndonesianTextPreprocessor
from database.db_helper import get_db_connection, init_db

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense, Dropout
    from tensorflow.keras.utils import to_categorical
except ImportError:
    print("[ERROR] TensorFlow belum terinstall. Jalankan: pip install tensorflow")
    sys.exit(1)


LABEL_MAP = {"Negatif": 0, "Netral": 1, "Positif": 2}
INV_LABEL_MAP = {0: "Negatif", 1: "Netral", 2: "Positif"}


def build_cnn_bilstm_model(vocab_size, embedding_dim, max_length, num_classes=3):
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
        Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"),
        MaxPooling1D(pool_size=2),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model


def train_pipeline(dataset_path=Config.SAMPLE_DATASET_PATH, epochs=25, batch_size=8):
    print("=================================================================")
    print("  PELATIHAN MODEL HIBRIDA CNN-BiLSTM ANALISIS SENTIMEN")
    print("=================================================================")

    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=["ulasan", "sentimen"])

    preprocessor = IndonesianTextPreprocessor()
    print(f"[1/5] Melakukan Text Preprocessing pada {len(df)} data ulasan...")
    df["teks_bersih"] = df["ulasan"].apply(preprocessor.preprocess)
    df["label_id"] = df["sentimen"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"])

    X_texts = df["teks_bersih"].values
    y_labels = df["label_id"].astype(int).values

    print("[2/5] Tokenizing & Padding Sequences...")
    tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_texts)
    sequences = tokenizer.texts_to_sequences(X_texts)
    X_padded = pad_sequences(sequences, maxlen=Config.MAX_SEQUENCE_LENGTH, padding="post", truncating="post")
    y_cat = to_categorical(y_labels, num_classes=3)

    X_train, X_test, y_train, y_test = train_test_split(
        X_padded, y_cat, test_size=0.2, random_state=42, stratify=y_labels
    )

    vocab_size = min(5000, len(tokenizer.word_index) + 1)
    print(f"[3/5] Membangun Arsitektur CNN-BiLSTM (Vocab Size: {vocab_size})...")
    model = build_cnn_bilstm_model(vocab_size, Config.EMBEDDING_DIM, Config.MAX_SEQUENCE_LENGTH)
    model.summary()

    print(f"[4/5] Melatih Model selama {epochs} epochs...")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    print("[5/5] Evaluasi Performa Model pada Data Uji...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    print("\n--- HASIL EVALUASI CONFUSION MATRIX ---")
    print(confusion_matrix(y_true, y_pred))
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_true, y_pred, target_names=["Negatif", "Netral", "Positif"], zero_division=0))
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall   : {rec*100:.2f}%")
    print(f"F1-Score : {f1*100:.2f}%")

    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    model.save(Config.MODEL_H5_PATH)
    with open(Config.TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)

    init_db()
    conn = get_db_connection()
    conn.execute(
        '''INSERT INTO model_training 
           (nama_model, akurasi, precision_val, recall_val, f1_score, jumlah_data, epochs, tanggal_latih)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
        (
            f"CNN-BiLSTM-{datetime.now().strftime('%Y%m%d-%H%M')}",
            round(acc, 4),
            round(prec, 4),
            round(rec, 4),
            round(f1, 4),
            len(df),
            epochs,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )
    conn.commit()
    conn.close()
    print(f"\n[SUKSES] Model tersimpan di: {Config.MODEL_H5_PATH}")


if __name__ == "__main__":
    train_pipeline()
