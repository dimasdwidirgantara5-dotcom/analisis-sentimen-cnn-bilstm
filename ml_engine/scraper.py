import argparse
import pandas as pd
from datetime import datetime

try:
    from google_play_scraper import reviews, Sort
except ImportError:
    reviews = None


def scrape_playstore_reviews(app_id: str, app_name: str, count: int = 200, output_csv: str = "hasil_scraping.csv"):
    if reviews is None:
        raise RuntimeError("Pustaka google-play-scraper belum terinstall. Jalankan: pip install google-play-scraper")

    print(f"Mengambil {count} ulasan untuk package: {app_id}...")
    result, _ = reviews(
        app_id,
        lang="id",
        country="id",
        sort=Sort.NEWEST,
        count=count
    )

    rows = []
    for item in result:
        score = item.get("score", 3)
        if score >= 4:
            auto_label = "Positif"
        elif score <= 2:
            auto_label = "Negatif"
        else:
            auto_label = "Netral"

        rows.append({
            "nama_pengguna": item.get("userName", "Anonim"),
            "aplikasi": app_name,
            "rating": score,
            "tanggal": item.get("at", datetime.now()).strftime("%Y-%m-%d"),
            "ulasan": item.get("content", ""),
            "sentimen": auto_label
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"[SELESAI] {len(df)} ulasan berhasil disimpan ke {output_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scraper Ulasan Aplikasi Layanan Masyarakat Google Play Store")
    parser.add_argument("--app_id", type=str, default="com.gov.dukcapil.mobile_id", help="Package Name Google Play Store")
    parser.add_argument("--app_name", type=str, default="Identitas Kependudukan Digital (IKD)", help="Nama Aplikasi")
    parser.add_argument("--count", type=int, default=100, help="Jumlah ulasan yang diambil")
    parser.add_argument("--output", type=str, default="data/hasil_scraping_playstore.csv", help="Path file CSV keluaran")
    args = parser.parse_args()

    scrape_playstore_reviews(args.app_id, args.app_name, args.count, args.output)
