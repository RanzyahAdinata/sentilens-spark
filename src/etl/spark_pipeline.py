"""Apache Spark (PySpark) Multi-Table Big Data ETL & Feature Engineering Pipeline.

Processes all 3,000,888 historical rows + 28,512 future rows across 6 relational tables
(train, test, stores, oil, holidays_events, transactions) for 54 real supermarkets
across 22 real cities and 33 named product categories.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    METRICS_DIR,
    PRODUCT_LABELS_ID,
    RAW_DATA_DIR,
    SPARK_ANALYTICS_DIR,
    SPARK_FUTURE_FEATURES_PATH,
    SPARK_TRAIN_FEATURES_PATH,
    SPARK_VAL_FEATURES_PATH,
    configure_java_home,
)


def create_spark_session(app_name: str = "StockLens-Spark-Supermarket-ETL") -> SparkSession:
    """Create a tuned local Apache Spark session."""
    java_home = configure_java_home()
    if java_home:
        print(f"[SPARK] Using JAVA_HOME={java_home}")

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_and_join_tables(spark: SparkSession) -> tuple[DataFrame, dict]:
    """Ingest all 6 supermarket CSV tables, audit 3M+ rows, clean, and join in Spark."""
    t0 = time.time()

    train_raw = (
        spark.read.csv(str(RAW_DATA_DIR / "train.csv"), header=True, inferSchema=True)
        .withColumn("dt", F.to_date("date", "yyyy-MM-dd"))
        .withColumn("sales", F.greatest(F.col("sales").cast("double"), F.lit(0.0)))
        .withColumn("onpromotion", F.coalesce(F.col("onpromotion").cast("double"), F.lit(0.0)))
        .withColumn("split", F.lit("train"))
    )

    test_raw = (
        spark.read.csv(str(RAW_DATA_DIR / "test.csv"), header=True, inferSchema=True)
        .withColumn("dt", F.to_date("date", "yyyy-MM-dd"))
        .withColumn("sales", F.lit(None).cast(DoubleType()))
        .withColumn("onpromotion", F.coalesce(F.col("onpromotion").cast("double"), F.lit(0.0)))
        .withColumn("split", F.lit("future"))
    )

    stores = (
        spark.read.csv(str(RAW_DATA_DIR / "stores.csv"), header=True, inferSchema=True)
        .withColumnRenamed("type", "store_type")
        .withColumnRenamed("cluster", "store_cluster")
    )

    # Clean & forward-fill oil prices (macroeconomic indicator)
    oil_raw = (
        spark.read.csv(str(RAW_DATA_DIR / "oil.csv"), header=True, inferSchema=True)
        .withColumn("dt", F.to_date("date", "yyyy-MM-dd"))
        .withColumn("oil_price", F.col("dcoilwtico").cast("double"))
        .select("dt", "oil_price")
    )
    w_oil_ff = Window.orderBy("dt").rowsBetween(Window.unboundedPreceding, 0)
    w_oil_bf = Window.orderBy("dt").rowsBetween(0, Window.unboundedFollowing)
    oil = oil_raw.withColumn(
        "oil_price",
        F.coalesce(
            F.last("oil_price", ignorenulls=True).over(w_oil_ff),
            F.first("oil_price", ignorenulls=True).over(w_oil_bf),
        ),
    )

    # Holidays & Events (exclude transferred holidays that were moved to another day)
    hol_raw = (
        spark.read.csv(str(RAW_DATA_DIR / "holidays_events.csv"), header=True, inferSchema=True)
        .withColumn("dt", F.to_date("date", "yyyy-MM-dd"))
        .filter((F.col("transferred") == False) | F.col("transferred").isNull())
    )
    nat_holidays = (
        hol_raw.filter(F.col("locale") == "National")
        .groupBy("dt")
        .agg(
            F.lit(1).alias("is_national_holiday"),
            F.max(F.when(F.col("type") == "Event", 1).otherwise(0)).alias("is_special_event"),
        )
    )
    local_holidays = (
        hol_raw.filter(F.col("locale").isin("Local", "Regional"))
        .groupBy("dt", F.col("locale_name").alias("city"))
        .agg(F.lit(1).alias("is_local_holiday"))
    )

    # Store daily customer foot traffic
    transactions = (
        spark.read.csv(str(RAW_DATA_DIR / "transactions.csv"), header=True, inferSchema=True)
        .withColumn("dt", F.to_date("date", "yyyy-MM-dd"))
        .select("dt", "store_nbr", F.col("transactions").cast("double").alias("store_transactions"))
    )

    # Audit full 3M+ historical rows
    n_train = train_raw.count()
    n_future = test_raw.count()
    st_audit = train_raw.join(F.broadcast(stores), on="store_nbr", how="left").agg(
        F.countDistinct("city").alias("n_cities"),
        F.countDistinct("state").alias("n_states"),
        F.countDistinct("store_nbr").alias("n_stores"),
        F.countDistinct("family").alias("n_products"),
        F.min("dt").alias("min_dt"),
        F.max("dt").alias("max_dt"),
        F.sum("sales").alias("total_sales_units"),
        F.avg(F.when(F.col("onpromotion") > 0, 1.0).otherwise(0.0)).alias("promo_rate"),
    ).collect()[0]

    fut_dates = test_raw.agg(F.min("dt").alias("fmin"), F.max("dt").alias("fmax")).collect()[0]

    audit = {
        "dataset": "Corporación Favorita Supermarket Sales (6 Relational Tables)",
        "train_rows": int(n_train),
        "future_rows": int(n_future),
        "total_rows": int(n_train + n_future),
        "n_cities": int(st_audit["n_cities"]),
        "n_states": int(st_audit["n_states"]),
        "n_stores": int(st_audit["n_stores"]),
        "n_products": int(st_audit["n_products"]),
        "n_time_series": int(st_audit["n_stores"] * st_audit["n_products"]),
        "history_date_range": f"{st_audit['min_dt']} to {st_audit['max_dt']}",
        "future_forecast_range": f"{fut_dates['fmin']} to {fut_dates['fmax']}",
        "total_historical_units": round(float(st_audit["total_sales_units"]), 1),
        "promo_rate_pct": round(float(st_audit["promo_rate"]) * 100.0, 2),
        "audit_seconds": round(time.time() - t0, 2),
    }

    with open(METRICS_DIR / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"[AUDIT] {audit['total_rows']:,} rows | {audit['n_cities']} real cities | "
          f"{audit['n_stores']} stores | {audit['n_products']} real product categories ({audit['audit_seconds']}s)")

    # Combine train + future and join all 6 tables cleanly
    combined = (
        train_raw.select("id", "dt", "store_nbr", "family", "sales", "onpromotion", "split")
        .unionByName(test_raw.select("id", "dt", "store_nbr", "family", "sales", "onpromotion", "split"))
        .dropDuplicates(["dt", "store_nbr", "family"])
        .join(F.broadcast(stores), on="store_nbr", how="left")
        .join(F.broadcast(oil), on="dt", how="left")
        .join(F.broadcast(nat_holidays), on="dt", how="left")
        .join(F.broadcast(local_holidays), on=["dt", "city"], how="left")
        .join(transactions, on=["dt", "store_nbr"], how="left")
        .withColumn("is_national_holiday", F.coalesce(F.col("is_national_holiday"), F.lit(0)))
        .withColumn("is_special_event", F.coalesce(F.col("is_special_event"), F.lit(0)))
        .withColumn("is_local_holiday", F.coalesce(F.col("is_local_holiday"), F.lit(0)))
        .withColumn("is_any_holiday", F.greatest(F.col("is_national_holiday"), F.col("is_local_holiday")))
        .withColumn("is_promo", F.when(F.col("onpromotion") > 0, F.lit(1)).otherwise(F.lit(0)))
    )

    # Forward-fill oil price across weekend/future dates where oil table had no entry
    w_dt_ff = Window.partitionBy("store_nbr", "family").orderBy("dt").rowsBetween(Window.unboundedPreceding, 0)
    combined = combined.withColumn(
        "oil_price",
        F.coalesce(F.last("oil_price", ignorenulls=True).over(w_dt_ff), F.lit(48.0)),
    )

    return combined, audit


def export_spark_sql_analytics(spark: SparkSession, df: DataFrame) -> None:
    """Run Spark SQL business analytics across all 3M historical supermarket rows."""
    hist = df.filter(F.col("split") == "train")
    hist.createOrReplaceTempView("supermarket_sales")

    # 1. City Summary (22 Real Cities)
    city_df = spark.sql("""
        SELECT
            city,
            FIRST(state) AS state,
            COUNT(DISTINCT store_nbr) AS n_stores,
            COUNT(*) AS total_records,
            ROUND(SUM(sales), 1) AS total_sales_units,
            ROUND(AVG(sales), 2) AS avg_daily_sales_per_sku,
            ROUND(100.0 * AVG(is_promo), 2) AS promo_rate_pct
        FROM supermarket_sales
        GROUP BY city
        ORDER BY total_sales_units DESC
    """).toPandas()
    city_df.to_csv(SPARK_ANALYTICS_DIR / "city_summary.csv", index=False)

    # 2. Product Category Summary (33 Real Named Categories)
    prod_df = spark.sql("""
        SELECT
            family,
            COUNT(*) AS total_records,
            ROUND(SUM(sales), 1) AS total_sales_units,
            ROUND(AVG(sales), 2) AS avg_daily_sales_per_store,
            ROUND(100.0 * AVG(is_promo), 2) AS promo_rate_pct,
            ROUND(AVG(CASE WHEN is_promo = 1 THEN sales END), 2) AS avg_sales_promo,
            ROUND(AVG(CASE WHEN is_promo = 0 THEN sales END), 2) AS avg_sales_regular,
            ROUND(AVG(CASE WHEN dayofweek(dt) IN (1, 7) THEN sales END), 2) AS avg_sales_weekend,
            ROUND(AVG(CASE WHEN dayofweek(dt) NOT IN (1, 7) THEN sales END), 2) AS avg_sales_weekday
        FROM supermarket_sales
        GROUP BY family
        ORDER BY total_sales_units DESC
    """).toPandas()
    prod_df["product_name_id"] = prod_df["family"].map(lambda x: PRODUCT_LABELS_ID.get(x, x))
    prod_df["weekend_lift_pct"] = (
        (prod_df["avg_sales_weekend"] - prod_df["avg_sales_weekday"]) / (prod_df["avg_sales_weekday"] + 1e-6) * 100.0
    ).round(1)
    prod_df.to_csv(SPARK_ANALYTICS_DIR / "product_summary.csv", index=False)

    # 3. Monthly Sales Trend (2013–2017)
    monthly_df = spark.sql("""
        SELECT
            DATE_FORMAT(dt, 'yyyy-MM') AS year_month,
            COUNT(*) AS n_records,
            ROUND(SUM(sales), 1) AS total_sales_units,
            ROUND(AVG(oil_price), 2) AS avg_oil_price,
            ROUND(100.0 * AVG(is_promo), 2) AS promo_rate_pct
        FROM supermarket_sales
        GROUP BY 1
        ORDER BY 1
    """).toPandas()
    monthly_df.to_csv(SPARK_ANALYTICS_DIR / "monthly_trend.csv", index=False)

    # 4. Day-of-Week & Payday Pattern (Supermarket Shopping Habits)
    dow_df = spark.sql("""
        SELECT
            dayofweek(dt) AS dow_num,
            CASE dayofweek(dt)
                WHEN 1 THEN 'Minggu'
                WHEN 2 THEN 'Senin'
                WHEN 3 THEN 'Selasa'
                WHEN 4 THEN 'Rabu'
                WHEN 5 THEN 'Kamis'
                WHEN 6 THEN 'Jumat'
                WHEN 7 THEN 'Sabtu'
            END AS day_name,
            ROUND(AVG(sales), 2) AS avg_sales_per_sku,
            ROUND(SUM(sales) / COUNT(DISTINCT dt), 1) AS avg_daily_total_units
        FROM supermarket_sales
        GROUP BY 1, 2
        ORDER BY 1
    """).toPandas()
    dow_df.to_csv(SPARK_ANALYTICS_DIR / "dow_pattern.csv", index=False)

    # 5. Payday & Holiday Demand Lift
    event_df = spark.sql("""
        SELECT
            CASE
                WHEN is_any_holiday = 1 THEN 'Hari Libur Nasional/Daerah'
                WHEN dayofmonth(dt) IN (1, 15, 16, 30, 31) THEN 'Tanggal Gajian (Payday)'
                WHEN dayofweek(dt) IN (1, 7) THEN 'Akhir Pekan Biasa'
                ELSE 'Hari Kerja Biasa'
            END AS day_category,
            COUNT(*) AS n_records,
            ROUND(AVG(sales), 2) AS avg_sales_per_sku,
            ROUND(100.0 * AVG(is_promo), 2) AS promo_rate_pct
        FROM supermarket_sales
        GROUP BY 1
        ORDER BY avg_sales_per_sku DESC
    """).toPandas()
    event_df.to_csv(SPARK_ANALYTICS_DIR / "calendar_impact.csv", index=False)

    print(f"[ANALYTICS] Exported 5 Spark SQL analytical summaries to {SPARK_ANALYTICS_DIR}")


def build_16day_safe_features(df: DataFrame) -> DataFrame:
    """Build 16-day-ahead leakage-free features via Spark Window functions.

    Every historical lag/rolling feature starts at t-16 or earlier so the exact same
    feature pipeline seamlessly forecasts TRUE future dates (test.csv: 2017-08-16..31).
    """
    # Filter to recent 2.5+ years (2015-01-01 onwards) for clean, modern training stability
    # while keeping 60 days of warmup before 2015-03-01
    df = df.filter(F.col("dt") >= F.lit("2015-01-01"))

    # 1. Temporal, Cyclical, & Supermarket Payday Features
    df = (
        df.withColumn("year", F.year("dt"))
        .withColumn("month", F.month("dt"))
        .withColumn("day_of_month", F.dayofmonth("dt"))
        .withColumn("day_of_week", F.dayofweek("dt"))  # 1=Sun .. 7=Sat
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("is_payday", F.when(F.col("day_of_month").isin(1, 15, 16, 30, 31), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("dow_sin", F.sin(F.lit(2.0 * math.pi) * F.col("day_of_week") / F.lit(7.0)))
        .withColumn("dow_cos", F.cos(F.lit(2.0 * math.pi) * F.col("day_of_week") / F.lit(7.0)))
        .withColumn("month_sin", F.sin(F.lit(2.0 * math.pi) * F.col("month") / F.lit(12.0)))
        .withColumn("month_cos", F.cos(F.lit(2.0 * math.pi) * F.col("month") / F.lit(12.0)))
        .withColumn("promo_x_weekend", F.col("onpromotion") * F.col("is_weekend"))
        .withColumn("promo_x_holiday", F.col("onpromotion") * F.col("is_any_holiday"))
        .withColumn("log_onpromotion", F.log1p(F.col("onpromotion")))
    )

    # 2. Encode string categorical columns cleanly into integer IDs (deterministic)
    for str_col, id_col in [("family", "family_id"), ("city", "city_id"), ("state", "state_id"), ("store_type", "store_type_id")]:
        w_enc = Window.orderBy(str_col)
        mapping = df.select(str_col).distinct().withColumn(id_col, F.dense_rank().over(w_enc) - F.lit(1))
        df = df.join(F.broadcast(mapping), on=str_col, how="left")

    # 3. Leakage-free Oil Z-Score Normalization (fit strictly on train < 2017-07-31)
    oil_stats = (
        df.filter(F.col("dt") < F.lit("2017-07-31"))
        .agg(F.mean("oil_price").alias("m"), F.stddev("oil_price").alias("s"))
        .collect()[0]
    )
    df = df.withColumn("oil_z", (F.col("oil_price") - F.lit(oil_stats["m"])) / F.lit(oil_stats["s"] or 1.0))

    # 4. Distributed Spark Window Lag & Rolling Features (strictly >= 16 days prior!)
    w_s = Window.partitionBy("store_nbr", "family").orderBy("dt")
    w_14 = w_s.rowsBetween(-29, -16)   # 14-day window ending 16 days ago
    w_28 = w_s.rowsBetween(-43, -16)   # 28-day window ending 16 days ago
    w_56 = w_s.rowsBetween(-71, -16)   # 56-day window ending 16 days ago
    w_promo_7 = w_s.rowsBetween(-7, 0) # Promo schedule is known in advance for future dates!

    df = (
        df.withColumn("lag_16_sales", F.lag("sales", 16).over(w_s))
        .withColumn("lag_21_sales", F.lag("sales", 21).over(w_s))
        .withColumn("lag_28_sales", F.lag("sales", 28).over(w_s))
        .withColumn("lag_35_sales", F.lag("sales", 35).over(w_s))
        .withColumn("lag_42_sales", F.lag("sales", 42).over(w_s))
        .withColumn("lag_56_sales", F.lag("sales", 56).over(w_s))
        .withColumn("same_dow_4w_avg", (
            F.coalesce(F.col("lag_21_sales"), F.lit(0.0))
            + F.coalesce(F.col("lag_28_sales"), F.lit(0.0))
            + F.coalesce(F.col("lag_35_sales"), F.lit(0.0))
            + F.coalesce(F.col("lag_42_sales"), F.lit(0.0))
        ) / F.lit(4.0))
        .withColumn("roll_mean_14d_sales", F.avg("sales").over(w_14))
        .withColumn("roll_std_14d_sales", F.coalesce(F.stddev("sales").over(w_14), F.lit(0.0)))
        .withColumn("roll_mean_28d_sales", F.avg("sales").over(w_28))
        .withColumn("roll_std_28d_sales", F.coalesce(F.stddev("sales").over(w_28), F.lit(0.0)))
        .withColumn("roll_max_28d_sales", F.max("sales").over(w_28))
        .withColumn("roll_mean_56d_sales", F.avg("sales").over(w_56))
        .withColumn("sales_momentum_14v56", F.col("roll_mean_14d_sales") / (F.col("roll_mean_56d_sales") + F.lit(1.0)))
        .withColumn("roll_mean_7d_promo", F.avg("onpromotion").over(w_promo_7))
        .withColumn("lag_16_transactions", F.lag("store_transactions", 16).over(w_s))
        .withColumn("roll_mean_28d_transactions", F.avg("store_transactions").over(w_28))
    )

    # 5. Leakage-Free Hierarchical Encodings (strictly on train < 2017-07-31)
    tr_only = df.filter(F.col("dt") < F.lit("2017-07-31"))
    fam_enc = tr_only.groupBy("family").agg(F.avg("sales").alias("family_avg_sales"))
    store_enc = tr_only.groupBy("store_nbr").agg(F.avg("sales").alias("store_avg_sales"))
    city_enc = tr_only.groupBy("city").agg(F.avg("sales").alias("city_avg_sales"))
    sf_enc = tr_only.groupBy("store_nbr", "family").agg(F.avg("sales").alias("store_family_avg_sales"))

    df = (
        df.join(F.broadcast(fam_enc), on="family", how="left")
        .join(F.broadcast(store_enc), on="store_nbr", how="left")
        .join(F.broadcast(city_enc), on="city", how="left")
        .join(F.broadcast(sf_enc), on=["store_nbr", "family"], how="left")
    )

    # Drop 56-day warmup period from start of 2015
    df = df.filter((F.col("split") == "future") | (F.col("dt") >= F.lit("2015-03-01")))

    # Fill any edge-case nulls safely
    fill_zero = [
        "lag_16_sales", "lag_21_sales", "lag_28_sales", "lag_35_sales", "lag_42_sales", "lag_56_sales",
        "same_dow_4w_avg", "roll_mean_14d_sales", "roll_std_14d_sales", "roll_mean_28d_sales",
        "roll_std_28d_sales", "roll_max_28d_sales", "roll_mean_56d_sales", "sales_momentum_14v56",
        "roll_mean_7d_promo", "lag_16_transactions", "roll_mean_28d_transactions",
        "family_avg_sales", "store_avg_sales", "city_avg_sales", "store_family_avg_sales",
    ]
    for c in fill_zero:
        df = df.withColumn(c, F.coalesce(F.col(c), F.lit(0.0)))

    return df.drop("store_transactions")


def run_spark_etl() -> dict:
    """Execute complete 6-table Apache Spark ETL pipeline."""
    t_start = time.time()
    spark = create_spark_session()
    try:
        combined, audit = load_and_join_tables(spark)
        export_spark_sql_analytics(spark, combined)

        featured = build_16day_safe_features(combined)

        # Temporal Split:
        # Train  : 2015-03-01 -> 2017-07-30
        # Val/Eval (16 days out-of-sample): 2017-07-31 -> 2017-08-15 (28,512 rows)
        # Future (16 days TRUE future)    : 2017-08-16 -> 2017-08-31 (28,512 rows)
        train_df = featured.filter((F.col("split") == "train") & (F.col("dt") < F.lit("2017-07-31"))).drop("split")
        val_df = featured.filter((F.col("split") == "train") & (F.col("dt") >= F.lit("2017-07-31"))).drop("split")
        future_df = featured.filter(F.col("split") == "future").drop("split")

        print("[WRITE] Saving Spark Parquet feature stores (train, val, future)...")
        train_df.repartition(16).write.mode("overwrite").parquet(str(SPARK_TRAIN_FEATURES_PATH))
        val_df.repartition(2).write.mode("overwrite").parquet(str(SPARK_VAL_FEATURES_PATH))
        future_df.repartition(2).write.mode("overwrite").parquet(str(SPARK_FUTURE_FEATURES_PATH))

        n_tr = spark.read.parquet(str(SPARK_TRAIN_FEATURES_PATH)).count()
        n_va = spark.read.parquet(str(SPARK_VAL_FEATURES_PATH)).count()
        n_fu = spark.read.parquet(str(SPARK_FUTURE_FEATURES_PATH)).count()
        n_cols = len(train_df.columns)
        elapsed = round(time.time() - t_start, 2)

        etl_summary = {
            "train_feature_rows": int(n_tr),
            "val_16d_rows": int(n_va),
            "future_16d_rows": int(n_fu),
            "total_feature_columns": int(n_cols),
            "val_date_range": "2017-07-31 to 2017-08-15",
            "future_date_range": "2017-08-16 to 2017-08-31",
            "etl_runtime_seconds": elapsed,
        }
        with open(METRICS_DIR / "etl_summary.json", "w", encoding="utf-8") as f:
            json.dump(etl_summary, f, indent=2)

        print(f"[SUCCESS] Spark ETL done in {elapsed}s | Train: {n_tr:,} | Val(16d): {n_va:,} | Future(16d): {n_fu:,} | Cols: {n_cols}")
        return etl_summary
    finally:
        spark.stop()


if __name__ == "__main__":
    run_spark_etl()
