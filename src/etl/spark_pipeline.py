"""Apache Spark (PySpark) Big Data ETL, Stockout-Aware Demand Recovery, and Feature Engineering.

Processes all 4.85M rows of FreshRetailNet-50K (4.5M train + 350k eval) natively in Spark
using Catalyst-optimized SQL expressions and Window functions (zero slow Python UDFs).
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
    RAW_EVAL_PATH,
    RAW_TRAIN_PATH,
    SPARK_ANALYTICS_DIR,
    SPARK_CLEANED_EVAL_PATH,
    SPARK_CLEANED_TRAIN_PATH,
    configure_java_home,
)


def create_spark_session(app_name: str = "StockLens-Spark-ETL") -> SparkSession:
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


def audit_raw_datasets(train_df: DataFrame, eval_df: DataFrame) -> dict:
    """Compute Big Data audit metrics across all 4.85M rows."""
    t0 = time.time()
    combined = train_df.unionByName(eval_df)

    stats = combined.agg(
        F.count("*").alias("total_rows"),
        F.countDistinct("city_id").alias("n_cities"),
        F.countDistinct("store_id").alias("n_stores"),
        F.countDistinct("product_id").alias("n_products"),
        F.countDistinct("first_category_id").alias("n_first_categories"),
        F.countDistinct("second_category_id").alias("n_second_categories"),
        F.countDistinct("third_category_id").alias("n_third_categories"),
        F.min("dt").alias("min_date"),
        F.max("dt").alias("max_date"),
        F.avg(F.when(F.col("stock_hour6_22_cnt") > 0, 1.0).otherwise(0.0)).alias("stockout_day_rate"),
        F.avg("stock_hour6_22_cnt").alias("avg_stockout_hours"),
        F.avg("sale_amount").alias("avg_sale_amount"),
        F.sum("sale_amount").alias("total_sale_volume"),
    ).collect()[0].asDict()

    train_rows = train_df.count()
    eval_rows = eval_df.count()

    # Check nulls across scalar columns
    scalar_cols = [
        "city_id", "store_id", "product_id", "dt", "sale_amount",
        "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag",
        "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
    ]
    null_exprs = [F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c) for c in scalar_cols]
    null_counts = combined.agg(*null_exprs).collect()[0].asDict()

    # Anomaly counts before cleaning
    anomalies = combined.agg(
        F.sum(F.when(F.col("discount") > 1.0, 1).otherwise(0)).alias("discount_gt_1"),
        F.sum(F.when(F.col("discount") < 0.0, 1).otherwise(0)).alias("discount_lt_0"),
        F.sum(F.when(F.col("sale_amount") < 0.0, 1).otherwise(0)).alias("negative_sales"),
    ).collect()[0].asDict()

    audit = {
        "dataset": "Dingdong-Inc/FreshRetailNet-50K",
        "train_rows": int(train_rows),
        "eval_rows": int(eval_rows),
        "total_rows": int(stats["total_rows"]),
        "n_cities": int(stats["n_cities"]),
        "n_stores": int(stats["n_stores"]),
        "n_products": int(stats["n_products"]),
        "n_first_categories": int(stats["n_first_categories"]),
        "n_second_categories": int(stats["n_second_categories"]),
        "n_third_categories": int(stats["n_third_categories"]),
        "n_time_series": int(train_df.select("store_id", "product_id").distinct().count()),
        "date_range": f"{stats['min_date']} to {stats['max_date']}",
        "stockout_day_rate_pct": round(float(stats["stockout_day_rate"]) * 100.0, 2),
        "avg_stockout_hours_per_day": round(float(stats["avg_stockout_hours"]), 2),
        "avg_sale_amount": round(float(stats["avg_sale_amount"]), 4),
        "total_sale_volume": round(float(stats["total_sale_volume"]), 2),
        "null_counts": {k: int(v) for k, v in null_counts.items()},
        "pre_cleaning_anomalies": {k: int(v) for k, v in anomalies.items()},
        "audit_seconds": round(time.time() - t0, 2),
    }

    audit_path = METRICS_DIR / "dataset_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"[AUDIT] {audit['total_rows']:,} rows | {audit['n_cities']} cities | "
          f"{audit['n_stores']} stores | {audit['n_products']} SKUs | "
          f"Stockout rate: {audit['stockout_day_rate_pct']}% ({audit['audit_seconds']}s)")
    return audit


def compute_hourly_profile(train_df: DataFrame) -> tuple[list[float], list[float]]:
    """Compute empirical hourly demand share (from non-stockout days) and stockout rate."""
    # Non-stockout days give unbiased intraday demand distribution across hours 0..23
    non_stockout = train_df.filter(F.col("stock_hour6_22_cnt") == 0)

    hour_sale_exprs = [F.avg(F.col("hours_sale")[h]).alias(f"h_sale_{h}") for h in range(24)]
    hour_oos_exprs = [F.avg(F.col("hours_stock_status")[h].cast("double")).alias(f"h_oos_{h}") for h in range(24)]

    sale_row = non_stockout.agg(*hour_sale_exprs).collect()[0]
    oos_row = train_df.agg(*hour_oos_exprs).collect()[0]

    raw_hourly_sales = [max(float(sale_row[f"h_sale_{h}"] or 0.0), 0.0) for h in range(24)]
    total_h = sum(raw_hourly_sales) or 1.0
    hourly_shares = [v / total_h for v in raw_hourly_sales]
    hourly_oos_rates = [float(oos_row[f"h_oos_{h}"] or 0.0) for h in range(24)]

    # Save hourly profile CSV for visualization & dashboard
    import pandas as pd

    hourly_df = pd.DataFrame({
        "hour": list(range(24)),
        "avg_hourly_sale_in_stock": [round(v, 5) for v in raw_hourly_sales],
        "demand_share_pct": [round(s * 100.0, 3) for s in hourly_shares],
        "stockout_rate_pct": [round(r * 100.0, 2) for r in hourly_oos_rates],
    })
    hourly_df.to_csv(SPARK_ANALYTICS_DIR / "hourly_profile.csv", index=False)
    print(f"[HOURLY] Saved intraday demand & stockout profile (peak hour: "
          f"{int(hourly_df.loc[hourly_df['demand_share_pct'].idxmax(), 'hour']):02d}:00)")
    return hourly_shares, hourly_oos_rates


def clean_and_recover_latent_demand(
    df: DataFrame,
    hourly_shares: list[float],
    p9995_cap: float,
) -> DataFrame:
    """Clean anomalies and compute Stockout-Aware Latent Demand using Spark SQL."""
    # 1. Data Cleaning: parse date, deduplicate, clamp anomalies, winsorize extreme tail
    cleaned = (
        df.withColumn("dt", F.to_date(F.col("dt"), "yyyy-MM-dd"))
        .dropDuplicates(["store_id", "product_id", "dt"])
        .withColumn("sale_amount", F.greatest(F.col("sale_amount"), F.lit(0.0)))
        .withColumn("sale_amount_clean", F.least(F.col("sale_amount"), F.lit(p9995_cap)))
        .withColumn("discount", F.least(F.greatest(F.col("discount"), F.lit(0.0)), F.lit(1.0)))
        .withColumn("discount_pct", F.round(F.lit(1.0) - F.col("discount"), 4))
        .withColumn("stock_hour6_22_cnt", F.least(F.greatest(F.col("stock_hour6_22_cnt"), F.lit(0)), F.lit(16)))
        .withColumn("is_stockout", F.when(F.col("stock_hour6_22_cnt") > 0, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("in_stock_ratio", (F.lit(16.0) - F.col("stock_hour6_22_cnt")) / F.lit(16.0))
    )

    # 2. Stockout-Aware Latent Demand Recovery using empirical hourly demand weights:
    # observed_demand_share = sum_{h=0..23} (1 - hours_stock_status[h]) * w_h
    share_terms = [
        (F.lit(1.0) - F.col("hours_stock_status")[h].cast("double")) * F.lit(float(hourly_shares[h]))
        for h in range(24)
    ]
    obs_share_expr = share_terms[0]
    for term in share_terms[1:]:
        obs_share_expr = obs_share_expr + term

    cleaned = cleaned.withColumn("observed_demand_share", F.least(F.greatest(obs_share_expr, F.lit(0.0)), F.lit(1.0)))

    # Recover censored demand on stockout days, bounded safely at 2.5x observed to avoid noise amplification
    recovered_raw = F.when(
        F.col("is_stockout") == 0,
        F.col("sale_amount_clean"),
    ).when(
        (F.col("sale_amount_clean") > 0) & (F.col("observed_demand_share") >= 0.25),
        F.least(
            F.col("sale_amount_clean") / F.col("observed_demand_share"),
            F.col("sale_amount_clean") * F.lit(2.5),
            F.lit(p9995_cap),
        ),
    ).when(
        (F.col("sale_amount_clean") > 0) & (F.col("observed_demand_share") < 0.25),
        F.least(F.col("sale_amount_clean") * F.lit(2.5), F.lit(p9995_cap)),
    ).otherwise(
        # Full-day stockout with 0 sales -> temporarily null so we can fill with recent 7d non-stockout avg
        F.lit(None).cast(DoubleType())
    )

    cleaned = cleaned.withColumn("recovered_demand_raw", recovered_raw)

    # Fill full-day zero-sale stockouts using store-product historical 7-day rolling mean
    w_fill = Window.partitionBy("store_id", "product_id").orderBy("dt").rowsBetween(-7, -1)
    cleaned = (
        cleaned.withColumn(
            "recovered_demand",
            F.coalesce(
                F.col("recovered_demand_raw"),
                F.avg("recovered_demand_raw").over(w_fill),
                F.col("sale_amount_clean"),
            ),
        )
        .withColumn("recovered_demand", F.greatest(F.col("recovered_demand"), F.col("sale_amount_clean")))
        .withColumn("estimated_lost_demand", F.greatest(F.col("recovered_demand") - F.col("sale_amount_clean"), F.lit(0.0)))
        .drop("recovered_demand_raw")
    )
    return cleaned


def build_distributed_features(df: DataFrame) -> DataFrame:
    """Create lag, rolling, temporal, weather, promo, and hierarchical features in Spark."""
    # 1. Temporal & Cyclical Encoding
    df = (
        df.withColumn("day_of_week", F.dayofweek("dt"))  # 1=Sun .. 7=Sat
        .withColumn("day_of_month", F.dayofmonth("dt"))
        .withColumn("month", F.month("dt"))
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), F.lit(1)).otherwise(F.lit(0)))
        .withColumn("dow_sin", F.sin(F.lit(2.0 * math.pi) * F.col("day_of_week") / F.lit(7.0)))
        .withColumn("dow_cos", F.cos(F.lit(2.0 * math.pi) * F.col("day_of_week") / F.lit(7.0)))
    )

    # 2. Weather & Promo Domain Interactions
    df = (
        df.withColumn("is_rainy", F.when(F.col("precpt") > 1.0, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("heavy_rain", F.when(F.col("precpt") > 10.0, F.lit(1)).otherwise(F.lit(0)))
        .withColumn("temp_humidity_idx", (F.col("avg_temperature") * F.col("avg_humidity")) / F.lit(100.0))
        .withColumn("promo_x_weekend", F.col("activity_flag") * F.col("is_weekend"))
        .withColumn("rain_x_weekend", F.col("is_rainy") * F.col("is_weekend"))
        .withColumn("discount_x_holiday", F.col("discount_pct") * F.col("holiday_flag"))
    )

    # 3. Leakage-Free Z-Score Normalization of Weather Covariates (fit strictly on train)
    weather_stats = (
        df.filter(F.col("split") == "train")
        .agg(
            F.mean("avg_temperature").alias("t_mean"),
            F.stddev("avg_temperature").alias("t_std"),
            F.mean("avg_humidity").alias("h_mean"),
            F.stddev("avg_humidity").alias("h_std"),
            F.mean("precpt").alias("p_mean"),
            F.stddev("precpt").alias("p_std"),
            F.mean("avg_wind_level").alias("w_mean"),
            F.stddev("avg_wind_level").alias("w_std"),
        )
        .collect()[0]
    )

    df = (
        df.withColumn("temp_z", (F.col("avg_temperature") - F.lit(weather_stats["t_mean"])) / F.lit(weather_stats["t_std"] or 1.0))
        .withColumn("humidity_z", (F.col("avg_humidity") - F.lit(weather_stats["h_mean"])) / F.lit(weather_stats["h_std"] or 1.0))
        .withColumn("precpt_z", (F.col("precpt") - F.lit(weather_stats["p_mean"])) / F.lit(weather_stats["p_std"] or 1.0))
        .withColumn("wind_z", (F.col("avg_wind_level") - F.lit(weather_stats["w_mean"])) / F.lit(weather_stats["w_std"] or 1.0))
    )

    # 4. Distributed Spark Window Lag & Rolling Features (strictly past days: no future leakage)
    w_series = Window.partitionBy("store_id", "product_id").orderBy("dt")
    w_roll_3 = w_series.rowsBetween(-3, -1)
    w_roll_7 = w_series.rowsBetween(-7, -1)
    w_roll_14 = w_series.rowsBetween(-14, -1)
    w_roll_28 = w_series.rowsBetween(-28, -1)

    df = (
        df.withColumn("lag_1_sale", F.lag("sale_amount_clean", 1).over(w_series))
        .withColumn("lag_2_sale", F.lag("sale_amount_clean", 2).over(w_series))
        .withColumn("lag_7_sale", F.lag("sale_amount_clean", 7).over(w_series))
        .withColumn("lag_14_sale", F.lag("sale_amount_clean", 14).over(w_series))
        .withColumn("lag_1_demand", F.lag("recovered_demand", 1).over(w_series))
        .withColumn("lag_2_demand", F.lag("recovered_demand", 2).over(w_series))
        .withColumn("lag_7_demand", F.lag("recovered_demand", 7).over(w_series))
        .withColumn("lag_14_demand", F.lag("recovered_demand", 14).over(w_series))
        .withColumn("lag_1_stockout", F.lag("stock_hour6_22_cnt", 1).over(w_series))
        .withColumn("lag_7_stockout", F.lag("stock_hour6_22_cnt", 7).over(w_series))
        .withColumn("roll_mean_3d_demand", F.avg("recovered_demand").over(w_roll_3))
        .withColumn("roll_mean_7d_demand", F.avg("recovered_demand").over(w_roll_7))
        .withColumn("roll_std_7d_demand", F.coalesce(F.stddev("recovered_demand").over(w_roll_7), F.lit(0.0)))
        .withColumn("roll_max_7d_demand", F.max("recovered_demand").over(w_roll_7))
        .withColumn("roll_mean_14d_demand", F.avg("recovered_demand").over(w_roll_14))
        .withColumn("roll_mean_28d_demand", F.avg("recovered_demand").over(w_roll_28))
        .withColumn("roll_mean_7d_sale", F.avg("sale_amount_clean").over(w_roll_7))
        .withColumn("roll_mean_14d_sale", F.avg("sale_amount_clean").over(w_roll_14))
        .withColumn("roll_stockout_rate_7d", F.avg("is_stockout").over(w_roll_7))
        .withColumn("roll_stockout_hrs_7d", F.avg("stock_hour6_22_cnt").over(w_roll_7))
        .withColumn("roll_discount_7d", F.avg("discount_pct").over(w_roll_7))
        .withColumn(
            "demand_momentum_7v28",
            F.col("roll_mean_7d_demand") / (F.col("roll_mean_28d_demand") + F.lit(0.05)),
        )
    )

    # 5. Leakage-Free Hierarchical Target Statistics (computed strictly on train split)
    train_only = df.filter(F.col("split") == "train")
    city_enc = train_only.groupBy("city_id").agg(
        F.avg("recovered_demand").alias("city_avg_demand"),
        F.avg("is_stockout").alias("city_stockout_rate"),
    )
    store_enc = train_only.groupBy("store_id").agg(
        F.avg("recovered_demand").alias("store_avg_demand"),
        F.avg("is_stockout").alias("store_stockout_rate"),
    )
    prod_enc = train_only.groupBy("product_id").agg(
        F.avg("recovered_demand").alias("product_avg_demand"),
        F.avg("is_stockout").alias("product_stockout_rate"),
    )
    cat1_enc = train_only.groupBy("first_category_id").agg(
        F.avg("recovered_demand").alias("cat1_avg_demand"),
    )

    df = (
        df.join(F.broadcast(city_enc), on="city_id", how="left")
        .join(F.broadcast(store_enc), on="store_id", how="left")
        .join(F.broadcast(prod_enc), on="product_id", how="left")
        .join(F.broadcast(cat1_enc), on="first_category_id", how="left")
    )

    # Drop the first 14 warm-up days in train where lag_14 is null; eval keeps 100% of its 350k rows
    df = df.filter((F.col("split") == "eval") | F.col("lag_14_demand").isNotNull())

    # Fill any edge-case nulls in rolling features with hierarchical fallback
    fallback_cols = [
        "lag_1_sale", "lag_2_sale", "lag_7_sale", "lag_14_sale",
        "lag_1_demand", "lag_2_demand", "lag_7_demand", "lag_14_demand",
        "roll_mean_3d_demand", "roll_mean_7d_demand", "roll_mean_14d_demand",
        "roll_mean_28d_demand", "roll_mean_7d_sale", "roll_mean_14d_sale",
    ]
    for col_name in fallback_cols:
        df = df.withColumn(col_name, F.coalesce(F.col(col_name), F.col("product_avg_demand"), F.lit(0.5)))

    zero_fill_cols = [
        "lag_1_stockout", "lag_7_stockout", "roll_std_7d_demand",
        "roll_max_7d_demand", "roll_stockout_rate_7d", "roll_stockout_hrs_7d",
        "roll_discount_7d", "demand_momentum_7v28",
    ]
    for col_name in zero_fill_cols:
        df = df.withColumn(col_name, F.coalesce(F.col(col_name), F.lit(0.0)))

    return df


def export_spark_sql_analytics(spark: SparkSession, cleaned_df: DataFrame) -> None:
    """Run Spark SQL analytical queries across 4.85M rows and export summaries."""
    cleaned_df.createOrReplaceTempView("fresh_retail")

    # 1. Multi-City Summary
    city_summary = spark.sql("""
        SELECT
            city_id,
            COUNT(*) AS total_records,
            COUNT(DISTINCT store_id) AS n_stores,
            COUNT(DISTINCT product_id) AS n_products,
            ROUND(SUM(sale_amount_clean), 2) AS total_observed_sales,
            ROUND(SUM(recovered_demand), 2) AS total_recovered_demand,
            ROUND(SUM(estimated_lost_demand), 2) AS total_lost_demand,
            ROUND(100.0 * SUM(estimated_lost_demand) / NULLIF(SUM(recovered_demand), 0), 2) AS lost_demand_pct,
            ROUND(100.0 * AVG(is_stockout), 2) AS stockout_day_rate_pct,
            ROUND(AVG(stock_hour6_22_cnt), 2) AS avg_stockout_hours,
            ROUND(AVG(discount_pct) * 100.0, 2) AS avg_discount_pct,
            ROUND(AVG(avg_temperature), 2) AS avg_temperature,
            ROUND(AVG(precpt), 2) AS avg_precpt
        FROM fresh_retail
        GROUP BY city_id
        ORDER BY total_recovered_demand DESC
    """).toPandas()
    city_summary.to_csv(SPARK_ANALYTICS_DIR / "city_summary.csv", index=False)

    # 2. First Category Summary
    cat_summary = spark.sql("""
        SELECT
            first_category_id,
            COUNT(*) AS total_records,
            COUNT(DISTINCT product_id) AS n_products,
            ROUND(AVG(sale_amount_clean), 4) AS avg_observed_sales,
            ROUND(AVG(recovered_demand), 4) AS avg_recovered_demand,
            ROUND(SUM(estimated_lost_demand), 2) AS total_lost_demand,
            ROUND(100.0 * SUM(estimated_lost_demand) / NULLIF(SUM(recovered_demand), 0), 2) AS lost_demand_pct,
            ROUND(100.0 * AVG(is_stockout), 2) AS stockout_day_rate_pct,
            ROUND(AVG(discount_pct) * 100.0, 2) AS avg_discount_pct
        FROM fresh_retail
        GROUP BY first_category_id
        ORDER BY avg_recovered_demand DESC
    """).toPandas()
    cat_summary.to_csv(SPARK_ANALYTICS_DIR / "category_summary.csv", index=False)

    # 3. Daily Trend (Observed vs Recovered Demand)
    daily_trend = spark.sql("""
        SELECT
            dt,
            FIRST(split) AS split,
            COUNT(*) AS n_records,
            ROUND(SUM(sale_amount_clean), 2) AS total_observed_sales,
            ROUND(SUM(recovered_demand), 2) AS total_recovered_demand,
            ROUND(SUM(estimated_lost_demand), 2) AS total_lost_demand,
            ROUND(100.0 * AVG(is_stockout), 2) AS stockout_day_rate_pct,
            ROUND(AVG(holiday_flag), 2) AS holiday_flag,
            ROUND(AVG(activity_flag) * 100.0, 2) AS promo_active_pct,
            ROUND(AVG(avg_temperature), 2) AS avg_temperature,
            ROUND(AVG(precpt), 2) AS avg_precpt
        FROM fresh_retail
        GROUP BY dt
        ORDER BY dt
    """).toPandas()
    daily_trend.to_csv(SPARK_ANALYTICS_DIR / "daily_trend.csv", index=False)

    # 4. Stockout Severity Impact
    stockout_severity = spark.sql("""
        SELECT
            CASE
                WHEN stock_hour6_22_cnt = 0 THEN '0h (In-Stock)'
                WHEN stock_hour6_22_cnt BETWEEN 1 AND 4 THEN '1-4h (Mild OOS)'
                WHEN stock_hour6_22_cnt BETWEEN 5 AND 8 THEN '5-8h (Moderate OOS)'
                WHEN stock_hour6_22_cnt BETWEEN 9 AND 12 THEN '9-12h (Severe OOS)'
                ELSE '13-16h (Critical OOS)'
            END AS stockout_bucket,
            COUNT(*) AS n_records,
            ROUND(AVG(sale_amount_clean), 4) AS avg_observed_sales,
            ROUND(AVG(recovered_demand), 4) AS avg_recovered_demand,
            ROUND(AVG(estimated_lost_demand), 4) AS avg_lost_demand
        FROM fresh_retail
        GROUP BY 1
        ORDER BY MIN(stock_hour6_22_cnt)
    """).toPandas()
    stockout_severity.to_csv(SPARK_ANALYTICS_DIR / "stockout_severity.csv", index=False)

    # 5. Weather & Promotion Sensitivity
    weather_promo = spark.sql("""
        SELECT
            CASE WHEN precpt > 5.0 THEN 'Heavy Rain (>5mm)'
                 WHEN precpt > 0.5 THEN 'Light Rain (0.5-5mm)'
                 ELSE 'Dry (<0.5mm)' END AS weather_regime,
            CASE WHEN activity_flag = 1 THEN 'Promo Active' ELSE 'Regular Price' END AS promo_status,
            CASE WHEN holiday_flag = 1 THEN 'Holiday/Weekend' ELSE 'Weekday' END AS day_type,
            COUNT(*) AS n_records,
            ROUND(AVG(sale_amount_clean), 4) AS avg_observed_sales,
            ROUND(AVG(recovered_demand), 4) AS avg_recovered_demand,
            ROUND(100.0 * AVG(is_stockout), 2) AS stockout_day_rate_pct
        FROM fresh_retail
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
    """).toPandas()
    weather_promo.to_csv(SPARK_ANALYTICS_DIR / "weather_promo_impact.csv", index=False)

    print(f"[ANALYTICS] Exported 5 Spark SQL analytical summaries to {SPARK_ANALYTICS_DIR}")


def run_spark_etl() -> dict:
    """Execute full Big Data Spark ETL pipeline."""
    t_start = time.time()
    spark = create_spark_session()

    try:
        print(f"[INGEST] Reading raw Parquet files via Apache Spark...")
        train_raw = spark.read.parquet(str(RAW_TRAIN_PATH)).withColumn("split", F.lit("train"))
        eval_raw = spark.read.parquet(str(RAW_EVAL_PATH)).withColumn("split", F.lit("eval"))

        # 1. Audit full 4.85M rows
        audit = audit_raw_datasets(train_raw.drop("split"), eval_raw.drop("split"))

        # 2. Compute empirical intraday demand share on train
        hourly_shares, _ = compute_hourly_profile(train_raw)

        # 3. Compute 99.95th percentile winsorization cap strictly on train
        p9995_cap = float(train_raw.approxQuantile("sale_amount", [0.9995], 0.001)[0])
        print(f"[CLEAN] Winsorization cap (p99.95 on train): {p9995_cap:.2f}")

        # 4. Clean & recover stockout-aware latent demand
        combined = train_raw.unionByName(eval_raw)
        cleaned = clean_and_recover_latent_demand(combined, hourly_shares, p9995_cap)

        # 5. Export Spark SQL Analytics (across all 4.85M rows)
        export_spark_sql_analytics(spark, cleaned)

        # 6. Distributed Feature Engineering (drop heavy 24-element arrays after recovery)
        tabular = cleaned.drop("hours_sale", "hours_stock_status")
        featured = build_distributed_features(tabular)

        train_feat = featured.filter(F.col("split") == "train").drop("split")
        eval_feat = featured.filter(F.col("split") == "eval").drop("split")

        print(f"[WRITE] Writing Spark Parquet feature stores...")
        train_feat.repartition(16).write.mode("overwrite").parquet(str(SPARK_CLEANED_TRAIN_PATH))
        eval_feat.repartition(4).write.mode("overwrite").parquet(str(SPARK_CLEANED_EVAL_PATH))

        n_train_out = spark.read.parquet(str(SPARK_CLEANED_TRAIN_PATH)).count()
        n_eval_out = spark.read.parquet(str(SPARK_CLEANED_EVAL_PATH)).count()
        n_cols = len(train_feat.columns)
        elapsed = round(time.time() - t_start, 2)

        etl_summary = {
            "train_feature_rows": int(n_train_out),
            "eval_feature_rows": int(n_eval_out),
            "total_features_columns": int(n_cols),
            "winsorization_cap_p9995": round(p9995_cap, 4),
            "etl_runtime_seconds": elapsed,
        }
        with open(METRICS_DIR / "etl_summary.json", "w", encoding="utf-8") as f:
            json.dump(etl_summary, f, indent=2)

        print(f"[SUCCESS] Spark ETL completed in {elapsed}s! "
              f"Train: {n_train_out:,} rows | Eval: {n_eval_out:,} rows | Cols: {n_cols}")
        return etl_summary
    finally:
        spark.stop()


if __name__ == "__main__":
    run_spark_etl()
