"""Central configuration for SentiLens-Spark (Indonesian E-Commerce Sentiment & Behavior Analytics)."""

from pathlib import Path
import os

# Project Directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
MODELS_DIR = ROOT_DIR / "models_artifacts"

for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# Raw & Processed Paths
RAW_REVIEWS_PATH = RAW_DATA_DIR / "indonesia_ecommerce_reviews_2026.parquet"
SPARK_TRAIN_PATH = PROCESSED_DATA_DIR / "train_reviews.parquet"
SPARK_TEST_PATH = PROCESSED_DATA_DIR / "test_reviews.parquet"
SPARK_ANALYTICS_DIR = PROCESSED_DATA_DIR / "analytics"
SPARK_ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)

# Live Inference Artifact (committed or generated for instant Streamlit demo)
LIVE_MODEL_PATH = MODELS_DIR / "sentilens_live_pipeline.joblib"

# Indonesian E-Commerce Apps on Google Play Store (Live 2026 Reviews)
PLAY_STORE_APPS: dict[str, str] = {
    "Shopee": "com.shopee.id",
    "Tokopedia": "com.tokopedia.tkpd",
    "Lazada": "com.lazada.android",
    "Blibli": "blibli.mobile.commerce",
}

# Supplementary Hugging Face Indonesian Tokopedia Product Reviews (40,607 reviews)
HF_TOKOPEDIA_REPO = "farhamu/tokopedia-product-reviews-2019"
HF_TOKOPEDIA_FILE = "tokopedia-product-reviews-2019.csv"

# Java Home auto-detection for macOS Homebrew OpenJDK 17
DEFAULT_JAVA_HOMES = [
    "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
    "/Library/Java/JavaVirtualMachines/openjdk-17.jdk/Contents/Home",
    "/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
]


def configure_java_home() -> str | None:
    """Ensure JAVA_HOME points to a valid JDK 17+ installation for PySpark."""
    if os.environ.get("JAVA_HOME") and Path(os.environ["JAVA_HOME"]).exists():
        return os.environ["JAVA_HOME"]
    for candidate in DEFAULT_JAVA_HOMES:
        if Path(candidate).exists():
            os.environ["JAVA_HOME"] = candidate
            os.environ["PATH"] = f"{candidate}/bin:" + os.environ.get("PATH", "")
            return candidate
    return None


RANDOM_SEED = 42

# Sentiment Labels (0=Negatif, 1=Netral, 2=Positif)
SENTIMENT_ID_TO_LABEL = {0: "Negatif", 1: "Netral", 2: "Positif"}
SENTIMENT_LABEL_TO_ID = {"Negatif": 0, "Netral": 1, "Positif": 2}

# 6 Real Indonesian E-Commerce Customer Behavior & Complaint Aspects
ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Pengiriman & Kurir": [
        "kirim", "pengiriman", "kurir", "ekspedisi", "paket", "antar", "pengantaran",
        "lama", "telat", "terlambat", "nyasar", "ongkir", "ongkos", "sampai", "pesanan",
    ],
    "Produk & Kemasan": [
        "barang", "produk", "rusak", "cacat", "palsu", "ori", "original", "sesuai",
        "kemasan", "packing", "penyok", "pecah", "kualitas", "bagus", "jelek", "kw",
    ],
    "Aplikasi & Teknis": [
        "aplikasi", "apk", "lemot", "berat", "error", "bug", "crash", "update",
        "login", "loading", "keluar", "force close", "ngelag", "lag", "jaringan", "sistem",
    ],
    "Pembayaran & Refund": [
        "bayar", "pembayaran", "cod", "refund", "pengembalian", "dana", "saldo",
        "paylater", "spaylater", "gopay", "transfer", "tipu", "penipuan", "rekening", "batal",
    ],
    "Harga & Promo": [
        "harga", "promo", "diskon", "voucher", "murah", "mahal", "gratis ongkir",
        "cashback", "koin", "potongan", "hemat", "biaya admin", "biaya layanan",
    ],
    "Layanan CS & Penjual": [
        "cs", "customer service", "admin", "penjual", "seller", "toko", "respon",
        "balas", "ramah", "bantu", "komplain", "laporan", "blokir", "pelayanan", "layanan",
    ],
}

# Indonesian Slang / Informal E-Commerce Normalization Dictionary
SLANG_MAP: dict[str, str] = {
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "ngga": "tidak", "nggak": "tidak",
    "nda": "tidak", "ndak": "tidak", "tdk": "tidak", "tak": "tidak", "enggak": "tidak",
    "bgt": "banget", "bgtt": "banget", "bangat": "banget", "bngt": "banget",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "buat": "untuk",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum", "blom": "belum",
    "apk": "aplikasi", "app": "aplikasi", "apps": "aplikasi",
    "brg": "barang", "brng": "barang", "dtg": "datang", "dtng": "datang",
    "krm": "kirim", "pengirimanya": "pengiriman", "pengirimannya": "pengiriman",
    "bgs": "bagus", "mantul": "mantap", "mantab": "mantap", "ok": "oke", "okey": "oke",
    "sy": "saya", "aku": "saya", "gw": "saya", "gue": "saya", "km": "kamu", "kalian": "anda",
    "tp": "tapi", "tpi": "tapi", "kl": "kalau", "klo": "kalau", "kalo": "kalau",
    "krn": "karena", "karna": "karena", "jd": "jadi", "jdi": "jadi", "sm": "sama",
    "smg": "semoga", "mksh": "terima kasih", "makasih": "terima kasih", "thx": "terima kasih",
    "tq": "terima kasih", "thanks": "terima kasih", "trs": "terus", "trus": "terus",
    "bkn": "bukan", "bs": "bisa", "bsa": "bisa", "lg": "lagi", "lgi": "lagi",
    "aja": "saja", "aj": "saja", "doang": "saja", "dpt": "dapat", "dapet": "dapat",
    "pke": "pakai", "pake": "pakai", "skrg": "sekarang", "skrng": "sekarang",
    "bnyk": "banyak", "byk": "banyak", "hrg": "harga", "ongkir": "ongkos kirim",
    "parahhh": "parah", "kecewaa": "kecewa", "lemottt": "lemot", "baguss": "bagus",
}

INDONESIAN_STOPWORDS: list[str] = [
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
    "adalah", "sebagai", "dalam", "atau", "juga", "saya", "anda", "kamu", "kita",
    "kami", "mereka", "nya", "ya", "yah", "nya", "di", "ke", "se", "ter", "kan",
    "jadi", "kalau", "karena", "saja", "lagi", "sudah", "masih", "akan", "ada",
    "sama", "bisa", "terus", "oleh", "saat", "bagi", "agar", "tentang", "pun",
]
