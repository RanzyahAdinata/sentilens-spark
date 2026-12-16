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
    SPARK_CLEANED_EVAL_PATH,
    SPARK_CLEANED_TRAIN_PATH,
)
from src.etl.spark_pipeline import create_spark_session
from src.models.metrics import (
    SPARK_MLLIB_FEATURES,
    compute_supermarket_business_impact,
    regression_metrics,
)


def train_spark_mllib_gbt() -> dict:
    """Train a distributed Spark MLlib Pipeline (VectorAssembler -> StandardScaler -> GBT)."""
    t0 = time.time()
    spark = create_spark_session("StockLens-Spark-MLlib")

    try:
        train_df = spark.read.parquet(str(SPARK_CLEANED_TRAIN_PATH))
        eval_df = spark.read.parquet(str(SPARK_CLEANED_EVAL_PATH))

        # Use a stratified/uniform 35% distributed sample (~1.3M rows) for fast local Spark GBT training
        train_sample = train_df.sample(withReplacement=False, fraction=0.35, seed=RANDOM_SEED).cache()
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
            labelCol="recovered_demand",
            predictionCol="pred_spark_gbt",
            maxIter=40,
            maxDepth=6,
            stepSize=0.1,
            subsamplingRate=0.8,
            seed=RANDOM_SEED,
        )

        pipeline = Pipeline(stages=[assembler, scaler, gbt])
        model = pipeline.fit(train_sample)

        # Distributed inference on all 350,000 eval rows
        preds_df = model.transform(eval_df).select(
            "store_id",
            "product_id",
            "dt",
            "is_stockout",
            "sale_amount_clean",
            "recovered_demand",
            F.greatest(F.col("pred_spark_gbt"), F.lit(0.0)).alias("pred_spark_gbt"),
        )

        preds_out_path = PROCESSED_DATA_DIR / "preds_spark_gbt.parquet"
        preds_df.write.mode("overwrite").parquet(str(preds_out_path))

        pdf = preds_df.toPandas()
        in_stock_mask = pdf["is_stockout"].values == 0

        m_all_latent = regression_metrics(pdf["recovered_demand"].values, pdf["pred_spark_gbt"].values)
        m_instock = regression_metrics(
            pdf.loc[in_stock_mask, "sale_amount_clean"].values,
            pdf.loc[in_stock_mask, "pred_spark_gbt"].values,
        )
        biz_all = compute_supermarket_business_impact(pdf["recovered_demand"].values, pdf["pred_spark_gbt"].values)

        elapsed = round(time.time() - t0, 2)
        result = {
            "model_name": "Spark MLlib GBT (Distributed)",
            "target": "recovered_demand",
            "train_rows": int(n_train),
            "eval_rows": int(len(pdf)),
            "runtime_seconds": elapsed,
            "metrics_all_latent": m_all_latent,
            "metrics_uncensored_instock": m_instock,
            "business_impact": biz_all,
        }

        with open(METRICS_DIR / "spark_mllib_results.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print(f"[SPARK-MLLIB] Done in {elapsed}s | "
              f"All-Eval WAPE: {m_all_latent['wape_pct']}% | RMSE: {m_all_latent['rmse']} | "
              f"In-Stock WAPE: {m_instock['wape_pct']}%")
        return result
    finally:
        spark.stop()


if __name__ == "__main__":
    train_spark_mllib_gbt()
