"""End-to-end orchestrator for SentiLens-Spark (Indonesian E-Commerce Sentiment & Behavior Analytics)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.download_data import collect_all_reviews
from src.config import METRICS_DIR, SPARK_ANALYTICS_DIR
from src.etl.spark_pipeline import run_spark_nlp_etl
from src.models.customer_behavior_clustering import run_customer_behavior_analysis
from src.models.train_ml_dl import run_nlp_benchmark
from src.models.train_spark_mllib import train_spark_mllib_nlp
from src.visualization.generate_charts import generate_all_charts


def sync_analytics_for_dashboard() -> None:
    dest = METRICS_DIR / "analytics"
    dest.mkdir(parents=True, exist_ok=True)
    for csv_file in SPARK_ANALYTICS_DIR.glob("*.csv"):
        shutil.copy2(csv_file, dest / csv_file.name)


def main() -> None:
    print("=" * 74)
    print("  SentiLens-Spark: Indonesian E-Commerce Sentiment & Behavior Pipeline")
    print("=" * 74)

    print("\n[STEP 1/6] Collecting 160k+ real Indonesian e-commerce reviews (up to Dec 2026)...")
    collect_all_reviews()

    print("\n[STEP 2/6] Running Apache Spark (PySpark) NLP ETL & 6-Aspect Mining...")
    run_spark_nlp_etl()
    sync_analytics_for_dashboard()

    print("\n[STEP 3/6] Running Unsupervised AI (K-Means) Customer Behavior Segmentation...")
    run_customer_behavior_analysis()

    print("\n[STEP 4/6] Training Distributed Apache Spark MLlib NLP Models...")
    train_spark_mllib_nlp()

    print("\n[STEP 5/6] Training TF-IDF ML, PyTorch DeepNet, Hybrid AI & Live Predictor...")
    run_nlp_benchmark()

    print("\n[STEP 6/6] Generating 9 Publication-Quality Indonesian Charts...")
    generate_all_charts()

    print("\n[DONE] Pipeline complete! Launch dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
