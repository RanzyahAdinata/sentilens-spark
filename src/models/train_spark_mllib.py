"""Distributed Big Data Machine Learning using Apache Spark MLlib (GBTRegressor)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SPARK_TRAIN_FEATURES_PATH,
    SPARK_VAL_FEATURES_PATH,
)
from src.etl.spark_pipeline import create_spark_session
from src.models.metrics import (
    SPARK_MLLIB_FEATURES,
    compute_supermarket_business_impact,
    regression_metrics,
)


def train_spark_mllib_gbt() -> dict:
    """Train distributed Spark MLlib Pipeline on log1p(sales) across 1.5M+ supermarket rows."""
    t0 = time.time()
    spark = create_spark_session("StockLens-Spark-MLlib")

    try:
        train_df = spark.read.parquet(str(SPARK_TRAIN_FEATURES_PATH)).withColumn(
            "log_sales", F.log1p(F.greatest(F.col("sales"), F.lit(0.0)))
        )
        val_df = spark.read.parquet(str(SPARK_VAL_FEATURES_PATH))

        # Distributed 45% sample (~700k rows) for fast local Spark GBT training
        train_sample = train_df.sample(withReplacement=False, fraction=0.45, seed=RANDOM_SEED).cache()
        n_train = train_sample.count()
        print(f"[SPARK-MLLIB] Training distributed GBTRegressor on {n_train:,} rows...")

        assembler = VectorAssembler(
            inputCols=SPARK_MLLIB_FEATURES,
            outputCol="raw_features",
            handleInvalid="keep",
        )
        scaler = StandardScaler(
            inputCol="raw_features",
            outputCol="features",
            withMean=True,
            withStd=True,
        )
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="log_sales",
            predictionCol="pred_log_spark",
            maxIter=40,
            maxDepth=6,
            stepSize=0.1,
            subsamplingRate=0.8,
            seed=RANDOM_SEED,
        )

        pipeline = Pipeline(stages=[assembler, scaler, gbt])
        model = pipeline.fit(train_sample)

        preds_df = model.transform(val_df).select(
            "store_nbr",
            "family",
            "dt",
            "sales",
            F.greatest(F.expm1(F.col("pred_log_spark")), F.lit(0.0)).alias("pred_spark_gbt"),
        )

        preds_out_path = PROCESSED_DATA_DIR / "preds_spark_gbt.parquet"
        preds_df.write.mode("overwrite").parquet(str(preds_out_path))

        pdf = preds_df.toPandas()
        m = regression_metrics(pdf["sales"].values, pdf["pred_spark_gbt"].values)
        biz = compute_supermarket_business_impact(pdf["sales"].values, pdf["pred_spark_gbt"].values)
        elapsed = round(time.time() - t0, 2)

        result = {
            "model_name": "Apache Spark MLlib GBT (Distributed)",
            "train_rows": int(n_train),
            "val_rows": int(len(pdf)),
            "runtime_seconds": elapsed,
            "metrics": m,
            "business_impact": biz,
        }
        with open(METRICS_DIR / "spark_mllib_results.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(f"[SPARK-MLLIB] Done in {elapsed}s | WAPE: {m['wape_pct']}% | RMSLE: {m['rmsle']} | R2: {m['r2']}")
        return result
    finally:
        spark.stop()


if __name__ == "__main__":
    train_spark_mllib_gbt()
