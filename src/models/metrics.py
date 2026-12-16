"""Evaluation metrics and Modern Supermarket Business Impact calculator."""

from __future__ import annotations

import numpy as np

from src.config import AVG_UNIT_MARGIN_IDR, AVG_UNIT_WASTE_COST_IDR


FEATURE_COLUMNS = [
    # Identifiers & Hierarchy encodings
    "city_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "management_group_id",
    "city_avg_demand",
    "city_stockout_rate",
    "store_avg_demand",
    "store_stockout_rate",
    "product_avg_demand",
    "product_stockout_rate",
    "cat1_avg_demand",
    # Temporal & Cyclical
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "holiday_flag",
    # Pricing & Promotion
    "discount",
    "discount_pct",
    "activity_flag",
    "promo_x_weekend",
    "discount_x_holiday",
    "roll_discount_7d",
    # Weather & Normalized Weather
    "avg_temperature",
    "avg_humidity",
    "precpt",
    "avg_wind_level",
    "is_rainy",
    "heavy_rain",
    "temp_humidity_idx",
    "rain_x_weekend",
    "temp_z",
    "humidity_z",
    "precpt_z",
    "wind_z",
    # Lag & Rolling Demand / Sales / Stockout History (strictly past t-1..t-28)
    "lag_1_sale",
    "lag_2_sale",
    "lag_7_sale",
    "lag_14_sale",
    "lag_1_demand",
    "lag_2_demand",
    "lag_7_demand",
    "lag_14_demand",
    "lag_1_stockout",
    "lag_7_stockout",
    "roll_mean_3d_demand",
    "roll_mean_7d_demand",
    "roll_std_7d_demand",
    "roll_max_7d_demand",
    "roll_mean_14d_demand",
    "roll_mean_28d_demand",
    "roll_mean_7d_sale",
    "roll_mean_14d_sale",
    "roll_stockout_rate_7d",
    "roll_stockout_hrs_7d",
    "demand_momentum_7v28",
]

# Compact feature subset for Spark MLlib GBT (fast distributed training on 3.8M rows)
SPARK_MLLIB_FEATURES = [
    "city_avg_demand",
    "store_avg_demand",
    "product_avg_demand",
    "cat1_avg_demand",
    "day_of_week",
    "is_weekend",
    "holiday_flag",
    "discount_pct",
    "activity_flag",
    "temp_z",
    "humidity_z",
    "precpt_z",
    "lag_1_demand",
    "lag_7_demand",
    "lag_14_demand",
    "roll_mean_3d_demand",
    "roll_mean_7d_demand",
    "roll_std_7d_demand",
    "roll_mean_14d_demand",
    "roll_mean_28d_demand",
    "roll_stockout_rate_7d",
    "demand_momentum_7v28",
]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute retail demand forecasting metrics (RMSE, MAE, WAPE, R2, Bias%)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum(np.abs(y_true))) + 1e-9
    wape = float(np.sum(np.abs(err)) / denom * 100.0)
    bias_pct = float(np.sum(err) / denom * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-9
    r2 = float(1.0 - ss_res / ss_tot)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "wape_pct": round(wape, 2),
        "r2": round(r2, 4),
        "bias_pct": round(bias_pct, 2),
    }


def compute_supermarket_business_impact(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_margin_idr: float = AVG_UNIT_MARGIN_IDR,
    unit_waste_cost_idr: float = AVG_UNIT_WASTE_COST_IDR,
) -> dict[str, float]:
    """Simulate 7-day supermarket fresh-produce inventory economics.

    - Overstock (pred > true): perishable spoilage / shrinkage cost.
    - Understock (true > pred): lost sales gross margin.
    - Fill rate: percentage of true customer demand fulfilled by forecasted stock.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)

    overstock_units = float(np.sum(np.maximum(y_pred - y_true, 0.0)))
    understock_units = float(np.sum(np.maximum(y_true - y_pred, 0.0)))
    fulfilled_units = float(np.sum(np.minimum(y_pred, y_true)))
    total_true_units = float(np.sum(y_true)) + 1e-9

    waste_cost_idr = overstock_units * unit_waste_cost_idr
    lost_margin_idr = understock_units * unit_margin_idr
    total_mismatch_cost_idr = waste_cost_idr + lost_margin_idr
    fill_rate_pct = (fulfilled_units / total_true_units) * 100.0

    return {
        "overstock_units": round(overstock_units, 1),
        "understock_units": round(understock_units, 1),
        "waste_cost_million_idr": round(waste_cost_idr / 1e6, 2),
        "lost_margin_million_idr": round(lost_margin_idr / 1e6, 2),
        "total_mismatch_cost_million_idr": round(total_mismatch_cost_idr / 1e6, 2),
        "fill_rate_pct": round(fill_rate_pct, 2),
    }
