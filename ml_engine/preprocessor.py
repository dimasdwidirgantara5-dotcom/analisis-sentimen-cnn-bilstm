import re
import json
import os
from config import Config

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    _factory = StemmerFactory()
    _sastrawi_stemmer = _factory.create_stemmer()
except Exception:
    _sastrawi_stemmer = None


STOPWORDS_ID = {
    "yang", "untuk", "pada", "ke", "para", "namun", "menurut", "antara", "dia",
    "dua", "ia", "seperti", "jika", "sehingga", "kembali", "dan", "ini", "karena",
    "oleh", "saat", "harus", "sementara", "setelah", "belum", "kami", "sekitar",
    "bagi", "serta", "di", "dari", "telah", "sebagai", "masih", "hal", "ketika",
    "adalah", "itu", "dalam", "bisa", "bahwa", "atau", "hanya", "kita", "dengan",
    "akan", "juga", "ada", "mereka", "sudah", "saya", "terhadap", "secara", "agar",
    "lain", "anda", "begitu", "mengapa", "kenapa", "yaitu", "yakni", "daripada",
    "itulah", "lagi", "maka", "tentang", "demi", "dimana", "kemana", "pula",
    "sambil", "sebelum", "sesudah", "supaya", "guna", "kah", "pun", "sampai",
    "sedangkan", "selagi", "sementara", "tatkala", "walau", "walaupun", "biar",
    "ny", "nya", "di", "ke", "se", "ku", "mu", "lah", "tah"
}


class IndonesianTextPreprocessor:
    def __init__(self, dict_path=Config.NORMALIZATION_DICT_PATH):
        self.norm_dict = {}
        if os.path.exists(dict_path):
            with open(dict_path, "r", encoding="utf-8") as f:
                self.norm_dict = json.load(f)

    def case_folding(self, text: str) -> str:
        return str(text).lower().strip()

    def cleaning(self, text: str) -> str:
        # Hapus URL, mention, hashtag, angka, dan tanda baca
        text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
        text = re.sub(r"@\w+|#\w+", " ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def normalization(self, text: str) -> str:
        words = text.split()
        normalized = [self.norm_dict.get(w, w) for w in words]
        return " ".join(normalized)

    def tokenizing(self, text: str) -> list:
        return [t for t in text.split() if len(t) > 1]

    def stopword_removal(self, tokens: list) -> list:
        # Pertahankan kata negasi penting ('tidak', 'bukan', 'jangan', 'kurang') untuk sentimen
        keep_negations = {"tidak", "bukan", "jangan", "kurang", "belum", "sangat"}
        return [t for t in tokens if (t not in STOPWORDS_ID or t in keep_negations)]

    def simple_stem_fallback(self, word: str) -> str:
        # Fallback ringan jika Sastrawi belum terpasang
        for suffix in ["nya", "lah", "kah", "kan", "an", "i"]:
            if word.endswith(suffix) and len(word) > len(suffix) + 3:
                word = word[:-len(suffix)]
                break
        for prefix in ["meng", "meny", "men", "mem", "me", "peng", "peny", "pen", "pem", "ber", "ter", "di", "ke", "se"]:
            if word.startswith(prefix) and len(word) > len(prefix) + 3:
                word = word[len(prefix):]
                break
        return word

    def stemming(self, tokens: list) -> list:
        if _sastrawi_stemmer is not None:
            joined = " ".join(tokens)
            stemmed_str = _sastrawi_stemmer.stem(joined)
            return stemmed_str.split()
        return [self.simple_stem_fallback(t) for t in tokens]

    def preprocess_detailed(self, text: str) -> dict:
        step1_case = self.case_folding(text)
        step2_clean = self.cleaning(step1_case)
        step3_norm = self.normalization(step2_clean)
        step4_tokens = self.tokenizing(step3_norm)
        step5_stop = self.stopword_removal(step4_tokens)
        step6_stem = self.stemming(step5_stop)
        final_text = " ".join(step6_stem)

        return {
            "teks_asli": text,
            "case_folding": step1_case,
            "cleaning": step2_clean,
            "normalization": step3_norm,
            "tokens": step4_tokens,
            "stopword_removed": step5_stop,
            "stemmed_tokens": step6_stem,
            "teks_bersih": final_text
        }

    def preprocess(self, text: str) -> str:
        return self.preprocess_detailed(text)["teks_bersih"]
