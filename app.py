import os
import io
import csv
from functools import wraps
from datetime import datetime
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, send_file
)
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import pandas as pd
from config import Config
from database.db_helper import get_db_connection, init_db, verify_user
from ml_engine.predictor import SentimentCNNBiLSTMPredictor

app = Flask(__name__)
app.config.from_object(Config)
os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)

# Inisialisasi Prediktor CNN-BiLSTM & Database
predictor = SentimentCNNBiLSTMPredictor()
init_db(predictor)


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Silakan login terlebih dahulu untuk mengakses sistem.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = verify_user(username, password)
        if user:
            session["user_id"] = user["id_user"]
            session["nama_lengkap"] = user["nama_lengkap"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            flash(f"Selamat datang, {user['nama_lengkap']}!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Username atau password salah. Gunakan admin / admin123.", "danger")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Anda telah keluar dari sistem.", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_db_connection()

    total_ulasan = conn.execute("SELECT COUNT(*) FROM ulasan").fetchone()[0]
    counts_rows = conn.execute(
        "SELECT label_sentimen, COUNT(*) as jml FROM hasil_klasifikasi GROUP BY label_sentimen"
    ).fetchall()

    counts = {"Positif": 0, "Negatif": 0, "Netral": 0}
    for r in counts_rows:
        counts[r["label_sentimen"]] = r["jml"]

    pct = {
        "Positif": round((counts["Positif"] / total_ulasan * 100), 1) if total_ulasan > 0 else 0,
        "Negatif": round((counts["Negatif"] / total_ulasan * 100), 1) if total_ulasan > 0 else 0,
        "Netral": round((counts["Netral"] / total_ulasan * 100), 1) if total_ulasan > 0 else 0,
    }

    latest_model = conn.execute(
        "SELECT * FROM model_training ORDER BY id_model DESC LIMIT 1"
    ).fetchone()

    app_stats = conn.execute('''
        SELECT a.nama_aplikasi,
               COUNT(u.id_ulasan) as total,
               SUM(CASE WHEN h.label_sentimen = 'Positif' THEN 1 ELSE 0 END) as positif,
               SUM(CASE WHEN h.label_sentimen = 'Negatif' THEN 1 ELSE 0 END) as negatif,
               SUM(CASE WHEN h.label_sentimen = 'Netral' THEN 1 ELSE 0 END) as netral
        FROM aplikasi a
        LEFT JOIN ulasan u ON a.id_aplikasi = u.id_aplikasi
        LEFT JOIN hasil_klasifikasi h ON u.id_ulasan = h.id_ulasan
        GROUP BY a.id_aplikasi
    ''').fetchall()

    recent_reviews = conn.execute('''
        SELECT u.id_ulasan, u.nama_pengguna, u.teks_asli, u.rating_bintang, u.tanggal_ulasan,
               a.nama_aplikasi, h.label_sentimen, h.skor_positif, h.skor_negatif, h.skor_netral
        FROM ulasan u
        JOIN aplikasi a ON u.id_aplikasi = a.id_aplikasi
        JOIN hasil_klasifikasi h ON u.id_ulasan = h.id_ulasan
        ORDER BY u.id_ulasan DESC LIMIT 8
    ''').fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        total_ulasan=total_ulasan,
        counts=counts,
        pct=pct,
        latest_model=latest_model,
        app_stats=app_stats,
        recent_reviews=recent_reviews,
        engine_mode=predictor.mode
    )

from urllib.parse import urlparse, parse_qs

def get_or_create_aplikasi(conn, target_input):
    raw = (target_input or "").strip() or "Aplikasi Google Play Store"
    package_name = ""
    if "play.google.com" in raw and "id=" in raw:
        pkg_list = parse_qs(urlparse(raw).query).get("id", [])
        package_name = pkg_list[0].strip() if pkg_list else ""
        nama_aplikasi = package_name or raw
    else:
        nama_aplikasi = raw

    if not package_name:
        slug = "".join(c.lower() if c.isalnum() else "." for c in nama_aplikasi).strip(".")
        package_name = f"playstore.{slug}" if slug else "com.playstore.app"

    existing = conn.execute(
        "SELECT id_aplikasi FROM aplikasi WHERE LOWER(nama_aplikasi) = LOWER(?) OR LOWER(package_name) = LOWER(?)",
        (nama_aplikasi, package_name)
    ).fetchone()
    if existing:
        return existing["id_aplikasi"]

    cur = conn.cursor()
    cur.execute(
        "INSERT INTO aplikasi (nama_aplikasi, package_name, instansi) VALUES (?, ?, ?)",
        (nama_aplikasi, package_name, "Google Play Store")
    )
    conn.commit()
    return cur.lastrowid
@app.route("/klasifikasi", methods=["GET", "POST"])
@login_required
def klasifikasi():
    conn = get_db_connection()
    aplikasi_list = conn.execute("SELECT * FROM aplikasi").fetchall()
    latest_model = conn.execute("SELECT * FROM model_training ORDER BY id_model DESC LIMIT 1").fetchone()
    id_model = latest_model["id_model"] if latest_model else 1

    single_result = None
    batch_summary = None

    if request.method == "POST":
        action_type = request.form.get("action_type")

        if action_type == "single":
            teks_ulasan = request.form.get("teks_ulasan", "").strip()
            id_aplikasi = get_or_create_aplikasi(conn, request.form.get("target_aplikasi", ""))
            nama_pengguna = request.form.get("nama_pengguna", "Pengguna Web").strip() or "Pengguna Web"
            rating_bintang = int(request.form.get("rating_bintang", 5))
            simpan_db = request.form.get("simpan_db") == "on"

            if not teks_ulasan:
                flash("Teks ulasan tidak boleh kosong.", "warning")
            else:
                single_result = predictor.predict(teks_ulasan)
                if simpan_db:
                    cur = conn.cursor()
                    cur.execute(
                        '''INSERT INTO ulasan (id_user, id_aplikasi, nama_pengguna, teks_asli, teks_bersih, rating_bintang, tanggal_ulasan)
                           VALUES (?, ?, ?, ?, ?, ?, ?)''',
                        (
                            session["user_id"],
                            id_aplikasi,
                            nama_pengguna,
                            teks_ulasan,
                            single_result["teks_bersih"],
                            rating_bintang,
                            datetime.now().strftime("%Y-%m-%d")
                        )
                    )
                    id_ulasan = cur.lastrowid
                    cur.execute(
                        '''INSERT INTO hasil_klasifikasi 
                           (id_ulasan, id_model, label_sentimen, skor_positif, skor_negatif, skor_netral, waktu_prediksi)
                           VALUES (?, ?, ?, ?, ?, ?, ?)''',
                        (
                            id_ulasan,
                            id_model,
                            single_result["label"],
                            single_result["probabilities"]["Positif"],
                            single_result["probabilities"]["Negatif"],
                            single_result["probabilities"]["Netral"],
                            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        )
                    )
                    conn.commit()
                    flash("Hasil klasifikasi berhasil disimpan ke basis data.", "success")

        elif action_type == "batch":
            file = request.files.get("file_csv")
            id_aplikasi = get_or_create_aplikasi(conn, request.form.get("target_aplikasi_batch", ""))

            if not file or not file.filename.endswith(".csv"):
                flash("Harap unggah berkas berformat .CSV yang memiliki kolom 'ulasan'.", "danger")
            else:
                try:
                    df = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
                    df.columns = [str(c).strip().lower() for c in df.columns]

                    rename_map = {}
                    for col in df.columns:
                        if col in ["content", "review", "review_text", "text", "komentar", "comment", "ulasan", "teks_evaluasi_pasien"]:
                            rename_map[col] = "ulasan"
                        elif col in ["username", "user_name", "author", "user", "nama"]:
                            rename_map[col] = "nama_pengguna"
                        elif col in ["score", "stars", "bintang", "rating", "rating_kepuasan_keseluruhan"]:
                            rename_map[col] = "rating"
                        elif col in ["at", "date", "created_at", "waktu", "tanggal", "timestamp_pelayanan"]:
                            rename_map[col] = "tanggal"
                    df = df.rename(columns=rename_map)

                    if "ulasan" not in df.columns:
                        flash(f"Kolom 'ulasan' tidak ditemukan. Kolom CSV Anda: {list(df.columns)}", "danger")
                    else:
                        cur = conn.cursor()
                        summary = {"total": 0, "Positif": 0, "Negatif": 0, "Netral": 0}
                        cur = conn.cursor()
                        summary = {"total": 0, "Positif": 0, "Negatif": 0, "Netral": 0}
                        for _, row in df.iterrows():
                            teks = str(row.get("ulasan", "")).strip()
                            if not teks or teks.lower() == "nan":
                                continue
                            nama_p = str(row.get("nama_pengguna", "Pengguna CSV"))
                            rating_p = int(row.get("rating", 3)) if str(row.get("rating", "")).isdigit() else 3
                            tgl_p = str(row.get("tanggal", datetime.now().strftime("%Y-%m-%d")))

                            pred = predictor.predict(teks)
                            cur.execute(
                                '''INSERT INTO ulasan (id_user, id_aplikasi, nama_pengguna, teks_asli, teks_bersih, rating_bintang, tanggal_ulasan)
                                   VALUES (?, ?, ?, ?, ?, ?, ?)''',
                                (session["user_id"], id_aplikasi, nama_p, teks, pred["teks_bersih"], rating_p, tgl_p)
                            )
                            id_ulasan = cur.lastrowid
                            cur.execute(
                                '''INSERT INTO hasil_klasifikasi 
                                   (id_ulasan, id_model, label_sentimen, skor_positif, skor_negatif, skor_netral, waktu_prediksi)
                                   VALUES (?, ?, ?, ?, ?, ?, ?)''',
                                (
                                    id_ulasan,
                                    id_model,
                                    pred["label"],
                                    pred["probabilities"]["Positif"],
                                    pred["probabilities"]["Negatif"],
                                    pred["probabilities"]["Netral"],
                                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                )
                            )
                            summary["total"] += 1
                            summary[pred["label"]] += 1

                        conn.commit()
                        batch_summary = summary
                        flash(f"Berhasil mengklasifikasikan {summary['total']} ulasan dari file CSV!", "success")
                except Exception as e:
                    flash(f"Terjadi kesalahan saat membaca CSV: {e}", "danger")

    conn.close()
    return render_template(
        "klasifikasi.html",
        aplikasi_list=aplikasi_list,
        single_result=single_result,
        batch_summary=batch_summary
    )


@app.route("/data-ulasan")
@login_required
def data_ulasan():
    filter_sentimen = request.args.get("sentimen", "ALL")
    filter_aplikasi = request.args.get("aplikasi", "ALL")
    search_q = request.args.get("q", "").strip()

    conn = get_db_connection()
    aplikasi_list = conn.execute("SELECT * FROM aplikasi").fetchall()

    query = '''
        SELECT u.id_ulasan, u.nama_pengguna, u.teks_asli, u.teks_bersih, u.rating_bintang, u.tanggal_ulasan,
               a.nama_aplikasi, h.label_sentimen, h.skor_positif, h.skor_negatif, h.skor_netral
        FROM ulasan u
        JOIN aplikasi a ON u.id_aplikasi = a.id_aplikasi
        JOIN hasil_klasifikasi h ON u.id_ulasan = h.id_ulasan
        WHERE 1=1
    '''
    params = []

    if filter_sentimen != "ALL":
        query += " AND h.label_sentimen = ?"
        params.append(filter_sentimen)
    if filter_aplikasi != "ALL":
        query += " AND a.id_aplikasi = ?"
        params.append(int(filter_aplikasi))
    if search_q:
        query += " AND (u.teks_asli LIKE ? OR u.nama_pengguna LIKE ?)"
        params.extend([f"%{search_q}%", f"%{search_q}%"])

    query += " ORDER BY u.id_ulasan DESC"
    rows = conn.execute(query, params).fetchall()
    conn.close()

    return render_template(
        "data_ulasan.html",
        rows=rows,
        aplikasi_list=aplikasi_list,
        filter_sentimen=filter_sentimen,
        filter_aplikasi=filter_aplikasi,
        search_q=search_q
    )


@app.route("/data-ulasan/delete/<int:id_ulasan>", methods=["POST"])
@login_required
def delete_ulasan(id_ulasan):
    conn = get_db_connection()
    conn.execute("DELETE FROM ulasan WHERE id_ulasan = ?", (id_ulasan,))
    conn.commit()
    conn.close()
    flash("Data ulasan berhasil dihapus.", "info")
    return redirect(url_for("data_ulasan"))


@app.route("/export-laporan")
@login_required
def export_laporan():
    conn = get_db_connection()
    rows = conn.execute('''
        SELECT u.id_ulasan, a.nama_aplikasi, u.nama_pengguna, u.tanggal_ulasan, u.rating_bintang,
               u.teks_asli, u.teks_bersih, h.label_sentimen, h.skor_positif, h.skor_negatif, h.skor_netral
        FROM ulasan u
        JOIN aplikasi a ON u.id_aplikasi = a.id_aplikasi
        JOIN hasil_klasifikasi h ON u.id_ulasan = h.id_ulasan
        ORDER BY u.id_ulasan DESC
    ''').fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID Ulasan", "Aplikasi", "Nama Pengguna", "Tanggal", "Rating",
        "Teks Ulasan Asli", "Teks Hasil Preprocessing", "Label Sentimen",
        "Skor Positif (%)", "Skor Negatif (%)", "Skor Netral (%)"
    ])
    for r in rows:
        writer.writerow([
            r["id_ulasan"], r["nama_aplikasi"], r["nama_pengguna"], r["tanggal_ulasan"],
            r["rating_bintang"], r["teks_asli"], r["teks_bersih"], r["label_sentimen"],
            r["skor_positif"], r["skor_negatif"], r["skor_netral"]
        ])

    mem = io.BytesIO()
    mem.write(output.getvalue().encode("utf-8-sig"))
    mem.seek(0)
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"Laporan_Analisis_Sentimen_{datetime.now().strftime('%Y%m%d')}.csv"
    )


@app.route("/aplikasi", methods=["GET", "POST"])
@login_required
def kelola_aplikasi():
    conn = get_db_connection()
    if request.method == "POST":
        nama_aplikasi = request.form.get("nama_aplikasi", "").strip()
        package_name = request.form.get("package_name", "").strip()
        instansi = request.form.get("instansi", "").strip()
        if nama_aplikasi and package_name and instansi:
            conn.execute(
                "INSERT INTO aplikasi (nama_aplikasi, package_name, instansi) VALUES (?, ?, ?)",
                (nama_aplikasi, package_name, instansi)
            )
            conn.commit()
            flash("Aplikasi layanan masyarakat baru berhasil ditambahkan.", "success")
        else:
            flash("Semua kolom wajib diisi.", "warning")

    aplikasi_list = conn.execute('''
        SELECT a.*, COUNT(u.id_ulasan) as jumlah_ulasan
        FROM aplikasi a
        LEFT JOIN ulasan u ON a.id_aplikasi = u.id_aplikasi
        GROUP BY a.id_aplikasi
    ''').fetchall()
    conn.close()
    return render_template("aplikasi.html", aplikasi_list=aplikasi_list)


@app.route("/evaluasi")
@login_required
def evaluasi():
    conn = get_db_connection()
    models = conn.execute("SELECT * FROM model_training ORDER BY id_model DESC").fetchall()
    conn.close()
    return render_template("evaluasi.html", models=models, engine_mode=predictor.mode)


# ================= REST API ENDPOINTS =================
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"status": "error", "message": "Parameter 'text' wajib diisi."}), 400
    result = predictor.predict(text)
    return jsonify({"status": "success", "data": result})


@app.route("/api/stats", methods=["GET"])
def api_stats():
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT label_sentimen, COUNT(*) as total FROM hasil_klasifikasi GROUP BY label_sentimen"
    ).fetchall()
    conn.close()
    stats = {"Positif": 0, "Negatif": 0, "Netral": 0}
    for r in rows:
        stats[r["label_sentimen"]] = r["total"]
    return jsonify({"status": "success", "data": stats})


if __name__ == "__main__":
    from wsgiref.simple_server import make_server, WSGIServer
    from socketserver import ThreadingMixIn

    class ThreadedWSGIServer(ThreadingMixIn, WSGIServer):
        daemon_threads = True

    print("====================================================")
    print("  SERVER WEB AKTIF: http://127.0.0.1:5000")
    print("  Tekan CTRL+C untuk menghentikan server")
    print("====================================================")
    with make_server("127.0.0.1", 5000, app, server_class=ThreadedWSGIServer) as httpd:
        httpd.serve_forever()