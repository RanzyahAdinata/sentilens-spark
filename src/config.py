"""Central configuration for StockLens-Spark (Multi-Region Supermarket Demand Forecasting)."""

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

# Dataset Source (Hugging Face: Corporación Favorita Store Sales — 3M+ Rows, Real Cities & Products)
HF_REPO_ID = "t4tiana/store-sales-time-series-forecasting"
RAW_FILES = [
    "train.csv",
    "test.csv",
    "stores.csv",
    "oil.csv",
    "holidays_events.csv",
    "transactions.csv",
]

# Processed Parquet Outputs (Apache Spark Feature Store)
SPARK_TRAIN_FEATURES_PATH = PROCESSED_DATA_DIR / "train_features.parquet"
SPARK_VAL_FEATURES_PATH = PROCESSED_DATA_DIR / "val_features.parquet"
SPARK_FUTURE_FEATURES_PATH = PROCESSED_DATA_DIR / "future_features.parquet"
SPARK_ANALYTICS_DIR = PROCESSED_DATA_DIR / "analytics"
SPARK_ANALYTICS_DIR.mkdir(parents=True, exist_ok=True)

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


# Modeling Configuration
RANDOM_SEED = 42

# Supermarket Unit Economics (Rupiah simulation for Indonesian modern retail context)
AVG_UNIT_MARGIN_IDR = 5500.0       # Rata-rata keuntungan bersih per unit produk terjual (Rp 5.500)
AVG_UNIT_OVERSTOCK_COST_IDR = 8500.0  # Rata-rata biaya simpan / penyusutan / barang tak terjual (Rp 8.500)

# Human-friendly Indonesian labels for the 33 real Supermarket Product Categories
PRODUCT_LABELS_ID: dict[str, str] = {
    "GROCERY I": "Bahan Pokok / Sembako",
    "BEVERAGES": "Minuman Kemasan",
    "PRODUCE": "Sayur & Buah Segar",
    "CLEANING": "Perlengkapan Kebersihan",
    "DAIRY": "Susu & Produk Olahan",
    "BREAD/BAKERY": "Roti & Kue Segar",
    "POULTRY": "Daging Ayam & Unggas",
    "MEATS": "Daging Sapi & Segar",
    "PERSONAL CARE": "Perawatan Diri",
    "DELI": "Makanan Siap Saji (Deli)",
    "HOME CARE": "Perawatan Rumah",
    "EGGS": "Telur Segar",
    "FROZEN FOODS": "Makanan Beku",
    "PREPARED FOODS": "Makanan Matang",
    "LIQUOR,WINE,BEER": "Minuman Khusus",
    "SEAFOOD": "Ikan & Seafood Segar",
    "GROCERY II": "Bahan Makanan Tambahan",
    "HOME AND KITCHEN I": "Peralatan Dapur I",
    "HOME AND KITCHEN II": "Peralatan Dapur II",
    "CELEBRATION": "Perlengkapan Pesta",
    "LINGERIE": "Pakaian Dalam",
    "LADIESWEAR": "Pakaian Wanita",
    "PLAYERS AND ELECTRONICS": "Elektronik Ringan",
    "AUTOMOTIVE": "Otomotif",
    "LAWN AND GARDEN": "Taman & Pekarangan",
    "PET SUPPLIES": "Kebutuhan Hewan Peliharaan",
    "BEAUTY": "Kecantikan & Kosmetik",
    "SCHOOL AND OFFICE SUPPLIES": "Alat Tulis & Kantor",
    "MAGAZINES": "Majalah & Bacaan",
    "HARDWARE": "Perkakas",
    "HOME APPLIANCES": "Peralatan Rumah Tangga",
    "BABY CARE": "Kebutuhan Bayi",
    "BOOKS": "Buku",
}


def format_product_name(family: str) -> str:
    """Return human-friendly Indonesian + original category name."""
    indo = PRODUCT_LABELS_ID.get(family)
    return f"{indo} ({family})" if indo else family
