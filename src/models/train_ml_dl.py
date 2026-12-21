"""Train & evaluate 6 AI approaches (Baseline, Spark MLlib, LightGBM, XGBoost, PyTorch DeepNet,
and StockLens Hybrid Ensemble) and generate TRUE 16-day future demand forecasts for all
33 real supermarket product categories across 22 real cities.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PRODUCT_LABELS_ID,
    RANDOM_SEED,
    SPARK_FUTURE_FEATURES_PATH,
    SPARK_TRAIN_FEATURES_PATH,
    SPARK_VAL_FEATURES_PATH,
)
from src.models.metrics import (
    FEATURE_COLUMNS,
    compute_supermarket_business_impact,
    regression_metrics,
)

CATEGORICAL_COLS = ["store_nbr", "family_id", "city_id", "state_id", "store_type_id", "store_cluster"]
EMBED_COLS = ["family_id", "city_id", "state_id", "store_type_id", "store_cluster"]


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class StockLensDeepNet(nn.Module):
    """PyTorch Entity-Embedding + Residual MLP for Multi-Region Supermarket Forecasting."""

    def __init__(self, cat_cardinalities: list[tuple[int, int]], num_continuous: int, hidden_dim: int = 192):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, d) for n, d in cat_cardinalities])
        emb_total = sum(d for _, d in cat_cardinalities)
        self.in_proj = nn.Sequential(
            nn.Linear(emb_total + num_continuous, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=0.15)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.15)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [x_num], dim=1)
        h = self.res2(self.res1(self.in_proj(x)))
        return self.head(h).squeeze(-1)


def load_feature_stores() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta_cols = ["dt", "store_nbr", "family", "city", "state", "store_type", "sales"]
    needed = list(dict.fromkeys(meta_cols + FEATURE_COLUMNS))
    print("[LOAD] Reading Apache Spark Parquet feature stores (train, val 16d, future 16d)...")
    tr = pq.read_table(SPARK_TRAIN_FEATURES_PATH, columns=needed).to_pandas()
    va = pq.read_table(SPARK_VAL_FEATURES_PATH, columns=needed).to_pandas()
    fu = pq.read_table(SPARK_FUTURE_FEATURES_PATH, columns=needed).to_pandas()

    for df in (tr, va, fu):
        df["dt"] = pd.to_datetime(df["dt"])
        for c in df.select_dtypes(include=["float64"]).columns:
            df[c] = df[c].astype(np.float32)
        for c in df.select_dtypes(include=["int64"]).columns:
            df[c] = df[c].astype(np.int32)

    print(f"[LOAD] Train: {len(tr):,} | Val(16d): {len(va):,} | True Future(16d): {len(fu):,}")
    return tr, va, fu


def train_lightgbm(X_tr, y_tr, X_es, y_es, X_va, X_fu):
    t0 = time.time()
    model = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr, np.log1p(np.maximum(y_tr, 0.0)),
        eval_set=[(X_es, np.log1p(np.maximum(y_es, 0.0)))],
        callbacks=[lgb.early_stopping(45, verbose=False)],
        categorical_feature=CATEGORICAL_COLS,
    )
    p_es = np.maximum(np.expm1(model.predict(X_es)), 0.0)
    p_va = np.maximum(np.expm1(model.predict(X_va)), 0.0)
    p_fu = np.maximum(np.expm1(model.predict(X_fu)), 0.0)
    elapsed = round(time.time() - t0, 2)
    print(f"[LightGBM] Best iter: {model.best_iteration_} | Time: {elapsed}s")
    return p_es, p_va, p_fu, model, elapsed


def train_xgboost(X_tr, y_tr, X_es, y_es, X_va, X_fu):
    t0 = time.time()
    model = xgb.XGBRegressor(
        n_estimators=700,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=40,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        early_stopping_rounds=40,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(
        X_tr, np.log1p(np.maximum(y_tr, 0.0)),
        eval_set=[(X_es, np.log1p(np.maximum(y_es, 0.0)))],
        verbose=False,
    )
    p_es = np.maximum(np.expm1(model.predict(X_es)), 0.0)
    p_va = np.maximum(np.expm1(model.predict(X_va)), 0.0)
    p_fu = np.maximum(np.expm1(model.predict(X_fu)), 0.0)
    elapsed = round(time.time() - t0, 2)
    print(f"[XGBoost] Best iter: {model.best_iteration} | Time: {elapsed}s")
    return p_es, p_va, p_fu, model, elapsed


def train_pytorch_deepnet(tr_df, es_df, va_df, fu_df, num_cols, max_train_rows=650_000, epochs=12, batch_size=4096):
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[PyTorch] Training StockLensDeepNet on device={device} (epochs={epochs})...")

    tr_sub = tr_df.sample(n=min(len(tr_df), max_train_rows), random_state=RANDOM_SEED)

    cat_maps, cardinalities = {}, []
    for col in EMBED_COLS:
        uniq = np.sort(tr_df[col].unique())
        cat_maps[col] = {int(v): i + 1 for i, v in enumerate(uniq)}
        n_cls = len(uniq) + 1
        cardinalities.append((n_cls, min(16, max(4, int(round(n_cls ** 0.5)) * 2))))

    def enc(df):
        arr = np.zeros((len(df), len(EMBED_COLS)), dtype=np.int64)
        for i, col in enumerate(EMBED_COLS):
            arr[:, i] = df[col].map(cat_maps[col]).fillna(0).astype(np.int64).values
        return arr

    scaler = StandardScaler()
    X_tr_n = np.clip(scaler.fit_transform(tr_sub[num_cols].fillna(0.0).values.astype(np.float32)), -8, 8)
    X_es_n = np.clip(scaler.transform(es_df[num_cols].fillna(0.0).values.astype(np.float32)), -8, 8)
    X_va_n = np.clip(scaler.transform(va_df[num_cols].fillna(0.0).values.astype(np.float32)), -8, 8)
    X_fu_n = np.clip(scaler.transform(fu_df[num_cols].fillna(0.0).values.astype(np.float32)), -8, 8)

    X_tr_c, X_es_c, X_va_c, X_fu_c = enc(tr_sub), enc(es_df), enc(va_df), enc(fu_df)
    y_tr = np.log1p(np.maximum(tr_sub["sales"].values.astype(np.float32), 0.0))
    y_es = np.log1p(np.maximum(es_df["sales"].values.astype(np.float32), 0.0))

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_c), torch.from_numpy(X_tr_n), torch.from_numpy(y_tr)),
        batch_size=batch_size, shuffle=True,
    )
    model = StockLensDeepNet(cardinalities, len(num_cols), hidden_dim=192).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.MSELoss()

    def predict_b(xc, xn):
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(xn), 16384):
                out.append(model(torch.from_numpy(xc[s:s+16384]).to(device), torch.from_numpy(xn[s:s+16384]).to(device)).cpu().numpy())
        return np.concatenate(out)

    hist, best_loss, best_state = [], float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for bc, bn, by in loader:
            bc, bn, by = bc.to(device), bn.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bc, bn), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        es_log = predict_b(X_es_c, X_es_n)
        es_mse = float(np.mean((es_log - y_es) ** 2))
        hist.append({"epoch": ep, "train_mse_log": round(tot / max(nb, 1), 5), "val_mse_log": round(es_mse, 5)})
        if es_mse < best_loss:
            best_loss = es_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  Epoch {ep:02d}/{epochs} | train_mse_log={hist[-1]['train_mse_log']:.5f} | val_mse_log={es_mse:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, MODELS_DIR / "stocklens_deepnet.pt")

    p_es = np.maximum(np.expm1(predict_b(X_es_c, X_es_n)), 0.0)
    p_va = np.maximum(np.expm1(predict_b(X_va_c, X_va_n)), 0.0)
    p_fu = np.maximum(np.expm1(predict_b(X_fu_c, X_fu_n)), 0.0)
    elapsed = round(time.time() - t0, 2)
    print(f"[PyTorch] Done in {elapsed}s | Best val_mse_log={best_loss:.5f}")
    return p_es, p_va, p_fu, hist, elapsed


def optimize_weights(y_true, preds_list):
    P = np.column_stack([np.log1p(np.maximum(p, 0.0)) for p in preds_list])
    yt = np.log1p(np.maximum(y_true, 0.0))

    def loss_fn(w):
        return float(np.sqrt(np.mean((P @ w - yt) ** 2)))

    res = minimize(
        loss_fn,
        np.ones(len(preds_list)) / len(preds_list),
        method="SLSQP",
        bounds=[(0.05, 0.85)] * len(preds_list),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    return res.x


def run_training_benchmark() -> None:
    tr_full, va_df, fu_df = load_feature_stores()

    # Early-stopping split inside train: last 16 days of train (2017-07-15..2017-07-30)
    # Never touches va_df (2017-07-31..2017-08-15) during tuning!
    es_cutoff = pd.Timestamp("2017-07-15")
    tr_df = tr_full[tr_full["dt"] < es_cutoff].reset_index(drop=True)
    es_df = tr_full[tr_full["dt"] >= es_cutoff].reset_index(drop=True)

    X_tr, y_tr = tr_df[FEATURE_COLUMNS], tr_df["sales"].values
    X_es, y_es = es_df[FEATURE_COLUMNS], es_df["sales"].values
    X_va, y_va = va_df[FEATURE_COLUMNS], va_df["sales"].values
    X_fu = fu_df[FEATURE_COLUMNS]

    # 1. Baseline Cara Lama (28-Day Moving Average without AI)
    va_naive = np.maximum(va_df["roll_mean_28d_sales"].values, 0.0)

    # 2. LightGBM
    es_lgb, va_lgb, fu_lgb, lgb_model, t_lgb = train_lightgbm(X_tr, y_tr, X_es, y_es, X_va, X_fu)

    fi_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_gain": lgb_model.booster_.feature_importance(importance_type="gain"),
    }).sort_values("importance_gain", ascending=False)
    fi_df["importance_gain_pct"] = (fi_df["importance_gain"] / fi_df["importance_gain"].sum() * 100.0).round(3)
    fi_df.to_csv(METRICS_DIR / "feature_importance.csv", index=False)

    # 3. XGBoost
    es_xgb, va_xgb, fu_xgb, _, t_xgb = train_xgboost(X_tr, y_tr, X_es, y_es, X_va, X_fu)

    # 4. PyTorch DeepNet
    num_cols = [c for c in FEATURE_COLUMNS if c not in EMBED_COLS]
    es_dl, va_dl, fu_dl, dl_hist, t_dl = train_pytorch_deepnet(tr_df, es_df, va_df, fu_df, num_cols=num_cols)
    pd.DataFrame(dl_hist).to_csv(METRICS_DIR / "pytorch_training_history.csv", index=False)

    # 5. StockLens Hybrid Ensemble (tuned strictly on es_df)
    w = optimize_weights(y_es, [es_lgb, es_xgb, es_dl])
    w_lgb, w_xgb, w_dl = [round(float(x), 4) for x in w]
    print(f"[ENSEMBLE] Optimal weights -> LightGBM: {w_lgb}, XGBoost: {w_xgb}, PyTorch DeepNet: {w_dl}")

    va_hybrid = np.expm1(w_lgb * np.log1p(va_lgb) + w_xgb * np.log1p(va_xgb) + w_dl * np.log1p(va_dl))
    fu_hybrid = np.expm1(w_lgb * np.log1p(fu_lgb) + w_xgb * np.log1p(fu_xgb) + w_dl * np.log1p(fu_dl))

    model_preds = {
        "Cara Lama (Rata-rata 28 Hari — Non-AI)": (va_naive, 0.1),
        "LightGBM (Gradient Boosting)": (va_lgb, t_lgb),
        "XGBoost (Histogram Boosting)": (va_xgb, t_xgb),
        "PyTorch DeepNet (Entity-Emb ResNet)": (va_dl, t_dl),
        "StockLens Hybrid Ensemble (LGB+XGB+DL)": (va_hybrid, round(t_lgb + t_xgb + t_dl, 2)),
    }

    # Merge Apache Spark MLlib GBT results
    spark_preds_path = PROCESSED_DATA_DIR / "preds_spark_gbt.parquet"
    spark_json_path = METRICS_DIR / "spark_mllib_results.json"
    if spark_preds_path.exists() and spark_json_path.exists():
        sp_df = pd.read_parquet(spark_preds_path)
        sp_df["dt"] = pd.to_datetime(sp_df["dt"])
        merged = va_df[["store_nbr", "family", "dt"]].merge(
            sp_df[["store_nbr", "family", "dt", "pred_spark_gbt"]],
            on=["store_nbr", "family", "dt"], how="left",
        )
        with open(spark_json_path, "r", encoding="utf-8") as f:
            sp_meta = json.load(f)
        model_preds["Apache Spark MLlib GBT (Distributed)"] = (
            merged["pred_spark_gbt"].fillna(pd.Series(va_lgb, index=merged.index)).values,
            sp_meta["runtime_seconds"],
        )

    rows_comp, rows_biz = [], []
    for name, (preds, rt) in model_preds.items():
        m = regression_metrics(y_va, preds)
        biz = compute_supermarket_business_impact(y_va, preds)
        rows_comp.append({"model": name, "runtime_sec": rt, **m})
        rows_biz.append({"model": name, **biz})

    comp_df = pd.DataFrame(rows_comp).sort_values("wape_pct")
    biz_df = pd.DataFrame(rows_biz).sort_values("total_mismatch_cost_billion_idr")

    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    biz_df.to_csv(METRICS_DIR / "business_impact.csv", index=False)
    with open(METRICS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "ensemble_weights": {"lightgbm": w_lgb, "xgboost": w_xgb, "pytorch_deepnet": w_dl},
            "val_rows": int(len(va_df)),
            "future_rows": int(len(fu_df)),
            "models": comp_df.to_dict(orient="records"),
            "business_impact": biz_df.to_dict(orient="records"),
        }, f, indent=2)

    # ---------------- EXPORT CLEAR VALIDATION & TRUE FUTURE FORECASTS ----------------
    # A. Validation 16-day comparison by Real Product Category (2017-07-31..2017-08-15)
    va_out = va_df[["dt", "city", "state", "store_nbr", "family", "onpromotion", "sales"]].copy()
    va_out["pred_naive"] = va_naive
    va_out["pred_hybrid"] = va_hybrid
    va_out["product_name_id"] = va_out["family"].map(lambda x: PRODUCT_LABELS_ID.get(x, x))

    val_prod_daily = va_out.groupby(["family", "product_name_id", "dt"], as_index=False).agg(
        actual_sales=("sales", "sum"),
        pred_naive=("pred_naive", "sum"),
        pred_hybrid=("pred_hybrid", "sum"),
    )
    val_prod_daily["dt"] = val_prod_daily["dt"].dt.strftime("%Y-%m-%d")
    val_prod_daily.to_csv(METRICS_DIR / "val_product_daily_forecasts.csv", index=False)

    # B. TRUE 16-DAY FUTURE FORECASTS (2017-08-16..2017-08-31) — THE CLEAR BUSINESS DELIVERY!
    fu_out = fu_df[["dt", "city", "state", "store_nbr", "family", "onpromotion", "is_any_holiday", "is_payday"]].copy()
    fu_out["forecast_units"] = np.round(fu_hybrid, 2)
    fu_out["product_name_id"] = fu_out["family"].map(lambda x: PRODUCT_LABELS_ID.get(x, x))
    fu_out["dt_str"] = fu_out["dt"].dt.strftime("%Y-%m-%d")

    # Compare future 16 days vs previous 16 days (va_df) per product & per city-product!
    prev_prod = va_out.groupby("family", as_index=False)["sales"].sum().rename(columns={"sales": "prev_16d_actual"})
    fut_prod_summary = (
        fu_out.groupby(["family", "product_name_id"], as_index=False)
        .agg(
            future_16d_forecast=("forecast_units", "sum"),
            avg_daily_forecast=("forecast_units", lambda s: s.sum() / 16.0),
            promo_items_total=("onpromotion", "sum"),
        )
        .merge(prev_prod, on="family", how="left")
    )
    fut_prod_summary["change_vs_prev_16d_pct"] = (
        (fut_prod_summary["future_16d_forecast"] - fut_prod_summary["prev_16d_actual"])
        / (fut_prod_summary["prev_16d_actual"] + 1.0) * 100.0
    ).round(1)
    fut_prod_summary["rekomendasi_stok"] = np.where(
        fut_prod_summary["change_vs_prev_16d_pct"] >= 5.0,
        "🔥 Tambah Stok (Permintaan Naik)",
        np.where(
            fut_prod_summary["change_vs_prev_16d_pct"] <= -5.0,
            "🟡 Kurangi Pesanan (Permintaan Turun)",
            "🟢 Pertahankan Stok (Stabil)",
        ),
    )
    fut_prod_summary = fut_prod_summary.sort_values("future_16d_forecast", ascending=False)
    for c in ["future_16d_forecast", "avg_daily_forecast", "prev_16d_actual"]:
        fut_prod_summary[c] = fut_prod_summary[c].round(1)
    fut_prod_summary.to_csv(METRICS_DIR / "future_product_summary.csv", index=False)

    # Daily future forecast by real product category (33 products × 16 future days = 528 rows)
    fut_prod_daily = fu_out.groupby(["family", "product_name_id", "dt_str"], as_index=False).agg(
        forecast_units=("forecast_units", "sum"),
        promo_items=("onpromotion", "sum"),
        is_holiday=("is_any_holiday", "max"),
        is_payday=("is_payday", "max"),
    ).rename(columns={"dt_str": "dt"})
    fut_prod_daily["forecast_units"] = fut_prod_daily["forecast_units"].round(1)
    fut_prod_daily.to_csv(METRICS_DIR / "future_product_daily.csv", index=False)

    # City × Product future 16-day summary (22 cities × 33 products = 726 rows)
    prev_cp = va_out.groupby(["city", "family"], as_index=False)["sales"].sum().rename(columns={"sales": "prev_16d_actual"})
    fut_city_prod = (
        fu_out.groupby(["city", "state", "family", "product_name_id"], as_index=False)
        .agg(
            n_stores=("store_nbr", "nunique"),
            future_16d_forecast=("forecast_units", "sum"),
            promo_items=("onpromotion", "sum"),
        )
        .merge(prev_cp, on=["city", "family"], how="left")
    )
    fut_city_prod["change_pct"] = (
        (fut_city_prod["future_16d_forecast"] - fut_city_prod["prev_16d_actual"])
        / (fut_city_prod["prev_16d_actual"] + 1.0) * 100.0
    ).round(1)
    for c in ["future_16d_forecast", "prev_16d_actual"]:
        fut_city_prod[c] = fut_city_prod[c].round(1)
    fut_city_prod.to_csv(METRICS_DIR / "future_city_product_summary.csv", index=False)

    print("\n================ MODEL BENCHMARK SUMMARY (16-DAY OUT-OF-SAMPLE) ================")
    print(comp_df[["model", "wape_pct", "rmsle", "rmse", "r2", "bias_pct"]].to_string(index=False))
    print("\n================ TOP 10 PRODUCTS FORECASTED FOR NEXT 16 DAYS (2017-08-16..31) ================")
    print(fut_prod_summary[["product_name_id", "family", "future_16d_forecast", "change_vs_prev_16d_pct", "rekomendasi_stok"]].head(10).to_string(index=False))


if __name__ == "__main__":
    run_training_benchmark()
