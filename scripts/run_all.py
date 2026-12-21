"""End-to-end orchestrator for StockLens-Spark (Multi-Region Supermarket Demand Forecasting)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.download_data import download_supermarket_dataset
from src.config import METRICS_DIR, SPARK_ANALYTICS_DIR
from src.etl.spark_pipeline import run_spark_etl
from src.models.train_ml_dl import run_training_benchmark
from src.models.train_spark_mllib import train_spark_mllib_gbt
from src.visualization.generate_charts import generate_all_charts


def sync_analytics_for_dashboard() -> None:
    dest = METRICS_DIR / "analytics"
    dest.mkdir(parents=True, exist_ok=True)
    for csv_file in SPARK_ANALYTICS_DIR.glob("*.csv"):
        shutil.copy2(csv_file, dest / csv_file.name)


def main() -> None:
    print("=" * 74)
    print("  StockLens-Spark: Multi-Region Supermarket Demand Forecasting Pipeline")
    print("=" * 74)

    print("\n[STEP 1/5] Downloading 6-table Supermarket dataset (3M+ rows)...")
    download_supermarket_dataset()

    print("\n[STEP 2/5] Running Apache Spark (PySpark) 6-table ETL & Feature Store...")
    run_spark_etl()
    sync_analytics_for_dashboard()

    print("\n[STEP 3/5] Training Distributed Apache Spark MLlib GBTRegressor...")
    train_spark_mllib_gbt()

    print("\n[STEP 4/5] Training LightGBM, XGBoost, PyTorch DeepNet & Hybrid Ensemble...")
    run_training_benchmark()

    print("\n[STEP 5/5] Generating 8 Publication-Quality Supermarket Figures...")
    generate_all_charts()

    print("\n[DONE] Pipeline complete! Launch dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
