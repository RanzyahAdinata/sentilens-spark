"""Evaluation metrics and Modern Supermarket Business Impact calculator."""

from __future__ import annotations

import numpy as np

from src.config import AVG_UNIT_MARGIN_IDR, AVG_UNIT_OVERSTOCK_COST_IDR

FEATURE_COLUMNS = [
    # Categorical IDs (Real Products, Cities, States, Store Types)
    "store_nbr",
    "family_id",
    "city_id",
    "state_id",
    "store_type_id",
    "store_cluster",
    # Hierarchical Historical Averages (leakage-free)
    "family_avg_sales",
    "store_avg_sales",
    "city_avg_sales",
    "store_family_avg_sales",
    # Temporal, Payday & Cyclical Calendar
    "year",
    "month",
    "day_of_month",
    "day_of_week",
    "is_weekend",
    "is_payday",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    # Holidays & Events
    "is_national_holiday",
    "is_local_holiday",
    "is_any_holiday",
    "is_special_event",
    # Promotions
    "onpromotion",
    "is_promo",
    "log_onpromotion",
    "roll_mean_7d_promo",
    "promo_x_weekend",
    "promo_x_holiday",
    # Macroeconomic Oil Price
    "oil_price",
    "oil_z",
    # 16-Day-Safe Lag & Rolling Demand History (zero future leakage)
    "lag_16_sales",
    "lag_21_sales",
    "lag_28_sales",
    "lag_35_sales",
    "lag_42_sales",
    "lag_56_sales",
    "same_dow_4w_avg",
    "roll_mean_14d_sales",
    "roll_std_14d_sales",
    "roll_mean_28d_sales",
    "roll_std_28d_sales",
    "roll_max_28d_sales",
    "roll_mean_56d_sales",
    "sales_momentum_14v56",
    "lag_16_transactions",
    "roll_mean_28d_transactions",
]

SPARK_MLLIB_FEATURES = [
    "family_avg_sales",
    "store_avg_sales",
    "city_avg_sales",
    "store_family_avg_sales",
    "day_of_week",
    "is_weekend",
    "is_payday",
    "is_any_holiday",
    "onpromotion",
    "roll_mean_7d_promo",
    "oil_z",
    "lag_16_sales",
    "lag_21_sales",
    "lag_28_sales",
    "same_dow_4w_avg",
    "roll_mean_14d_sales",
    "roll_mean_28d_sales",
    "roll_std_28d_sales",
    "roll_mean_56d_sales",
    "sales_momentum_14v56",
    "roll_mean_28d_transactions",
]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute retail demand forecasting metrics (WAPE %, RMSLE, RMSE, MAE, R2, Bias%)."""
    y_true = np.maximum(np.asarray(y_true, dtype=np.float64), 0.0)
    y_pred = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    rmsle = float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))
    denom = float(np.sum(np.abs(y_true))) + 1e-9
    wape = float(np.sum(np.abs(err)) / denom * 100.0)
    bias_pct = float(np.sum(err) / denom * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-9
    r2 = float(1.0 - ss_res / ss_tot)

    return {
        "wape_pct": round(wape, 2),
        "rmsle": round(rmsle, 4),
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2": round(r2, 4),
        "bias_pct": round(bias_pct, 2),
    }


def compute_supermarket_business_impact(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_margin_idr: float = AVG_UNIT_MARGIN_IDR,
    unit_overstock_cost_idr: float = AVG_UNIT_OVERSTOCK_COST_IDR,
) -> dict[str, float]:
    """Simulate 16-day supermarket inventory mismatch economics across 54 stores & 22 cities."""
    y_true = np.maximum(np.asarray(y_true, dtype=np.float64), 0.0)
    y_pred = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)

    overstock_units = float(np.sum(np.maximum(y_pred - y_true, 0.0)))
    understock_units = float(np.sum(np.maximum(y_true - y_pred, 0.0)))
    fulfilled_units = float(np.sum(np.minimum(y_pred, y_true)))
    total_true_units = float(np.sum(y_true)) + 1e-9

    overstock_cost_b = (overstock_units * unit_overstock_cost_idr) / 1e9
    understock_cost_b = (understock_units * unit_margin_idr) / 1e9
    total_cost_b = overstock_cost_b + understock_cost_b
    fill_rate_pct = (fulfilled_units / total_true_units) * 100.0

    return {
        "overstock_units": round(overstock_units, 1),
        "understock_units": round(understock_units, 1),
        "overstock_cost_billion_idr": round(overstock_cost_b, 2),
        "lost_margin_billion_idr": round(understock_cost_b, 2),
        "total_mismatch_cost_billion_idr": round(total_cost_b, 2),
        "fill_rate_pct": round(fill_rate_pct, 2),
    }
