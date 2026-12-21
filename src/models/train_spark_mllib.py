"""Distributed Big Data NLP Models using Apache Spark MLlib (LogisticRegression & NaiveBayes)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.feature import HashingTF, IDF, StopWordsRemover, Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    INDONESIAN_STOPWORDS,
    METRICS_DIR,
    SPARK_TEST_PATH,
    SPARK_TRAIN_PATH,
)
from src.etl.spark_pipeline import create_spark_session
from src.models.metrics import classification_metrics, compute_confusion_dict


def train_spark_mllib_nlp() -> list[dict]:
    """Train distributed Spark MLlib TF-IDF + LogisticRegression & NaiveBayes pipelines."""
    spark = create_spark_session("SentiLens-Spark-MLlib-NLP")
    results: list[dict] = []

    try:
        train_df = spark.read.parquet(str(SPARK_TRAIN_PATH)).select("clean_text", "sentiment_id").cache()
        test_df = spark.read.parquet(str(SPARK_TEST_PATH)).select("clean_text", "sentiment_id").cache()

        n_tr = train_df.count()
        n_te = test_df.count()
        print(f"[SPARK-MLLIB] Loaded distributed NLP splits -> Train: {n_tr:,} | Test: {n_te:,}")

        tokenizer = Tokenizer(inputCol="clean_text", outputCol="tokens")
        remover = StopWordsRemover(inputCol="tokens", outputCol="filtered", stopWords=INDONESIAN_STOPWORDS)
        tf = HashingTF(inputCol="filtered", outputCol="raw_tf", numFeatures=32768)
        idf = IDF(inputCol="raw_tf", outputCol="features", minDocFreq=3)

        # 1. Spark MLlib Logistic Regression
        t0 = time.time()
        lr = LogisticRegression(featuresCol="features", labelCol="sentiment_id", maxIter=25, regParam=0.05)
        lr_pipe = Pipeline(stages=[tokenizer, remover, tf, idf, lr])
        lr_model = lr_pipe.fit(train_df)
        lr_preds = lr_model.transform(test_df).select("sentiment_id", "prediction").toPandas()
        lr_m = classification_metrics(lr_preds["sentiment_id"].values, lr_preds["prediction"].values)
        lr_rt = round(time.time() - t0, 2)
        results.append({
            "model": "Apache Spark MLlib — Logistic Regression (Distributed)",
            "runtime_sec": lr_rt,
            **lr_m,
            "confusion_matrix": compute_confusion_dict(lr_preds["sentiment_id"].values, lr_preds["prediction"].values),
        })
        print(f"[SPARK-MLLIB LR] Done in {lr_rt}s | Acc: {lr_m['accuracy_pct']}% | Weighted-F1: {lr_m['weighted_f1_pct']}%")

        # 2. Spark MLlib Naive Bayes
        t1 = time.time()
        nb = NaiveBayes(featuresCol="features", labelCol="sentiment_id", smoothing=1.0)
        nb_pipe = Pipeline(stages=[tokenizer, remover, tf, idf, nb])
        nb_model = nb_pipe.fit(train_df)
        nb_preds = nb_model.transform(test_df).select("sentiment_id", "prediction").toPandas()
        nb_m = classification_metrics(nb_preds["sentiment_id"].values, nb_preds["prediction"].values)
        nb_rt = round(time.time() - t1, 2)
        results.append({
            "model": "Apache Spark MLlib — Naive Bayes (Distributed)",
            "runtime_sec": nb_rt,
            **nb_m,
            "confusion_matrix": compute_confusion_dict(nb_preds["sentiment_id"].values, nb_preds["prediction"].values),
        })
        print(f"[SPARK-MLLIB NB] Done in {nb_rt}s | Acc: {nb_m['accuracy_pct']}% | Weighted-F1: {nb_m['weighted_f1_pct']}%")

        with open(METRICS_DIR / "spark_mllib_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return results
    finally:
        spark.stop()


if __name__ == "__main__":
    train_spark_mllib_nlp()
