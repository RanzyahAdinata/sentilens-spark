"""Central configuration for StockLens-Spark project."""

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

# Dataset Source (Hugging Face: FreshRetailNet-50K)
HF_REPO_ID = "Dingdong-Inc/FreshRetailNet-50K"
RAW_TRAIN_PATH = RAW_DATA_DIR / "train.parquet"
RAW_EVAL_PATH = RAW_DATA_DIR / "eval.parquet"

# Processed Parquet Outputs (Spark Feature Store)
SPARK_CLEANED_TRAIN_PATH = PROCESSED_DATA_DIR / "train_features.parquet"
SPARK_CLEANED_EVAL_PATH = PROCESSED_DATA_DIR / "eval_features.parquet"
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

# Business Context Parameters (Supermarket & Modern Retail Simulation)
# Unit economics in USD-equivalent or normalized units for perishable fresh produce
AVG_UNIT_MARGIN_IDR = 6500.0       # Average gross margin per fresh SKU unit (Rp 6.500)
AVG_UNIT_WASTE_COST_IDR = 11000.0  # Average cost of spoiled/unsold perishable unit (Rp 11.000)
