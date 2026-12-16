"""Train & benchmark LightGBM (Naive vs Stockout-Aware), XGBoost, PyTorch Deep Learning,
and StockLens Hybrid Ensemble on the Spark-engineered Parquet feature store.
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

# macOS convenience: preload bundled libomp if Homebrew libomp is not installed
if sys.platform == "darwin" and not Path("/opt/homebrew/opt/libomp/lib/libomp.dylib").exists():
    for _candidate in [
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "sklearn" / ".dylibs" / "libomp.dylib",
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "torch" / "lib" / "libomp.dylib",
    ]:
        if _candidate.exists():
            try:
                ctypes.CDLL(str(_candidate))
                break
            except OSError:
                pass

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
    RANDOM_SEED,
    SPARK_CLEANED_EVAL_PATH,
    SPARK_CLEANED_TRAIN_PATH,
)
from src.models.metrics import (
    FEATURE_COLUMNS,
    compute_supermarket_business_impact,
    regression_metrics,
)

CATEGORICAL_COLS = [
    "city_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "management_group_id",
]

EMBED_COLS = ["city_id", "first_category_id", "second_category_id", "management_group_id"]


class ResidualBlock(nn.Module):
    """Pre-activation style Residual MLP block for tabular demand forecasting."""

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
    """Deep Learning Entity-Embedding + Residual MLP architecture for Fresh Retail Demand."""

    def __init__(self, cat_cardinalities: list[tuple[int, int]], num_continuous: int, hidden_dim: int = 192):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(num_classes, emb_dim) for num_classes, emb_dim in cat_cardinalities]
        )
        total_emb_dim = sum(emb_dim for _, emb_dim in cat_cardinalities)

        self.input_proj = nn.Sequential(
            nn.Linear(total_emb_dim + num_continuous, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=0.15)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [x_num], dim=1)
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        # Predict in log1p space -> non-negative demand after expm1
        return self.head(h).squeeze(-1)


def load_spark_feature_stores() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Spark-engineered Parquet feature stores efficiently with PyArrow."""
    needed_cols = list(
        dict.fromkeys(
            ["store_id", "product_id", "dt", "is_stockout", "stock_hour6_22_cnt",
             "sale_amount_clean", "recovered_demand", "estimated_lost_demand"]
            + FEATURE_COLUMNS
        )
    )
    print("[LOAD] Reading Spark Parquet feature stores via PyArrow...")
    train_df = pq.read_table(SPARK_CLEANED_TRAIN_PATH, columns=needed_cols).to_pandas()
    eval_df = pq.read_table(SPARK_CLEANED_EVAL_PATH, columns=needed_cols).to_pandas()

    # Downcast float64 -> float32 to minimize RAM footprint across ~4.15M rows
    for df in (train_df, eval_df):
        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = df[col].astype(np.float32)
        for col in df.select_dtypes(include=["int64"]).columns:
            df[col] = df[col].astype(np.int32)

    train_df["dt"] = pd.to_datetime(train_df["dt"])
    eval_df["dt"] = pd.to_datetime(eval_df["dt"])
    print(f"[LOAD] Train: {len(train_df):,} rows | Eval: {len(eval_df):,} rows | Features: {len(FEATURE_COLUMNS)}")
    return train_df, eval_df


def train_lightgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_eval: pd.DataFrame,
    label: str,
) -> tuple[np.ndarray, np.ndarray, lgb.LGBMRegressor, float]:
    """Train a LightGBM regressor in log1p demand space for heteroscedastic retail stability."""
    t0 = time.time()
    model = lgb.LGBMRegressor(
        n_estimators=700,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=80,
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
        X_tr,
        np.log1p(np.maximum(y_tr, 0.0)),
        eval_set=[(X_val, np.log1p(np.maximum(y_val, 0.0)))],
        callbacks=[lgb.early_stopping(40, verbose=False)],
        categorical_feature=CATEGORICAL_COLS,
    )
    val_pred = np.maximum(np.expm1(model.predict(X_val)), 0.0)
    eval_pred = np.maximum(np.expm1(model.predict(X_eval)), 0.0)
    elapsed = round(time.time() - t0, 2)
    print(f"[{label}] Best iter: {model.best_iteration_} | Time: {elapsed}s")
    return val_pred, eval_pred, model, elapsed


def train_xgboost(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_eval: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, xgb.XGBRegressor, float]:
    """Train histogram-based XGBoost on Stockout-Aware latent demand."""
    t0 = time.time()
    model = xgb.XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        early_stopping_rounds=35,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(
        X_tr,
        np.log1p(np.maximum(y_tr, 0.0)),
        eval_set=[(X_val, np.log1p(np.maximum(y_val, 0.0)))],
        verbose=False,
    )
    val_pred = np.maximum(np.expm1(model.predict(X_val)), 0.0)
    eval_pred = np.maximum(np.expm1(model.predict(X_eval)), 0.0)
    elapsed = round(time.time() - t0, 2)
    print(f"[XGBoost] Best iter: {model.best_iteration} | Time: {elapsed}s")
    return val_pred, eval_pred, model, elapsed


def train_pytorch_deepnet(
    tr_df: pd.DataFrame,
    val_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    num_cols: list[str],
    max_train_rows: int = 800_000,
    epochs: int = 10,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, list[dict], float]:
    """Train PyTorch Entity-Embedding + Residual MLP on MPS/CPU."""
    t0 = time.time()
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[PyTorch] Training StockLensDeepNet on device={device} (epochs={epochs})...")

    # Subsample train if huge for fast convergence while keeping full val & eval
    if len(tr_df) > max_train_rows:
        tr_sub = tr_df.sample(n=max_train_rows, random_state=RANDOM_SEED)
    else:
        tr_sub = tr_df

    # Map categorical IDs to contiguous indices [0..K], reserving 0 for unseen
    cat_maps: dict[str, dict[int, int]] = {}
    cardinalities: list[tuple[int, int]] = []
    for col in EMBED_COLS:
        uniq = np.sort(tr_df[col].unique())
        cat_maps[col] = {int(v): i + 1 for i, v in enumerate(uniq)}
        n_classes = len(uniq) + 1
        emb_dim = min(16, max(4, int(round(n_classes ** 0.5)) * 2))
        cardinalities.append((n_classes, emb_dim))

    def encode_cats(df: pd.DataFrame) -> np.ndarray:
        arr = np.zeros((len(df), len(EMBED_COLS)), dtype=np.int64)
        for i, col in enumerate(EMBED_COLS):
            m = cat_maps[col]
            arr[:, i] = df[col].map(m).fillna(0).astype(np.int64).values
        return arr

    scaler = StandardScaler()
    X_tr_num = scaler.fit_transform(tr_sub[num_cols].fillna(0.0).values.astype(np.float32))
    X_val_num = scaler.transform(val_df[num_cols].fillna(0.0).values.astype(np.float32))
    X_eval_num = scaler.transform(eval_df[num_cols].fillna(0.0).values.astype(np.float32))

    # Clip extreme standardized values for neural network stability
    X_tr_num = np.clip(X_tr_num, -8.0, 8.0)
    X_val_num = np.clip(X_val_num, -8.0, 8.0)
    X_eval_num = np.clip(X_eval_num, -8.0, 8.0)

    X_tr_cat = encode_cats(tr_sub)
    X_val_cat = encode_cats(val_df)
    X_eval_cat = encode_cats(eval_df)

    y_tr = np.log1p(np.maximum(tr_sub["recovered_demand"].values.astype(np.float32), 0.0))
    y_val = np.log1p(np.maximum(val_df["recovered_demand"].values.astype(np.float32), 0.0))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_cat), torch.from_numpy(X_tr_num), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = StockLensDeepNet(cardinalities, num_continuous=len(num_cols), hidden_dim=192).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    def predict_batches(x_cat: np.ndarray, x_num: np.ndarray) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(x_num), 16384):
                bc = torch.from_numpy(x_cat[start : start + 16384]).to(device)
                bn = torch.from_numpy(x_num[start : start + 16384]).to(device)
                out = model(bc, bn).cpu().numpy()
                preds.append(out)
        return np.concatenate(preds)

    history = []
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for bc, bn, by in train_loader:
            bc, bn, by = bc.to(device), bn.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bc, bn)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_log_pred = predict_batches(X_val_cat, X_val_num)
        val_loss = float(np.mean((val_log_pred - y_val) ** 2))
        history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / max(n_batches, 1), 5),
            "val_mse_log": round(val_loss, 5),
        })
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  Epoch {epoch:02d}/{epochs} | train_loss={history[-1]['train_loss']:.5f} | val_mse_log={val_loss:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, MODELS_DIR / "stocklens_deepnet.pt")

    val_pred = np.maximum(np.expm1(predict_batches(X_val_cat, X_val_num)), 0.0)
    eval_pred = np.maximum(np.expm1(predict_batches(X_eval_cat, X_eval_num)), 0.0)
    elapsed = round(time.time() - t0, 2)
    print(f"[PyTorch] Done in {elapsed}s | Best val_mse_log={best_val_loss:.5f}")
    return val_pred, eval_pred, history, elapsed


def optimize_ensemble_weights(
    y_val: np.ndarray,
    preds_list: list[np.ndarray],
) -> np.ndarray:
    """Find optimal non-negative convex weights minimizing RMSE (smooth) on validation week."""
    P = np.column_stack(preds_list)

    def loss_fn(w: np.ndarray) -> float:
        blend = P @ w
        return float(np.sqrt(np.mean((blend - y_val) ** 2)))

    init = np.ones(len(preds_list)) / len(preds_list)
    bounds = [(0.05, 0.90)] * len(preds_list)
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, init, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x


def run_training_benchmark() -> None:
    """Run full AI model training, evaluation, and supermarket business impact benchmark."""
    train_df, eval_df = load_spark_feature_stores()

    # Strict Temporal Validation Split: last 7 days of train -> validation, earlier days -> train
    max_train_dt = train_df["dt"].max()
    val_cutoff = max_train_dt - pd.Timedelta(days=6)
    tr_mask = train_df["dt"] < val_cutoff
    val_mask = train_df["dt"] >= val_cutoff

    tr_df = train_df.loc[tr_mask].reset_index(drop=True)
    val_df = train_df.loc[val_mask].reset_index(drop=True)
    print(f"[SPLIT] Train: {len(tr_df):,} rows (< {val_cutoff.date()}) | "
          f"Val: {len(val_df):,} rows (>= {val_cutoff.date()}) | "
          f"Test/Eval: {len(eval_df):,} rows ({eval_df['dt'].min().date()} -> {eval_df['dt'].max().date()})")

    X_tr = tr_df[FEATURE_COLUMNS]
    X_val = val_df[FEATURE_COLUMNS]
    X_eval = eval_df[FEATURE_COLUMNS]

    y_tr_raw = tr_df["sale_amount_clean"].values
    y_val_raw = val_df["sale_amount_clean"].values
    y_tr_latent = tr_df["recovered_demand"].values
    y_val_latent = val_df["recovered_demand"].values

    y_eval_raw = eval_df["sale_amount_clean"].values
    y_eval_latent = eval_df["recovered_demand"].values
    in_stock_mask = eval_df["is_stockout"].values == 0

    # 1. LightGBM (Naive Raw Sales — ignores stockout censoring)
    val_lgb_naive, eval_lgb_naive, _, t_lgb_naive = train_lightgbm(
        X_tr, y_tr_raw, X_val, y_val_raw, X_eval, label="LightGBM-Naive"
    )

    # 2. LightGBM (Stockout-Aware Latent Demand)
    val_lgb_sa, eval_lgb_sa, lgb_sa_model, t_lgb_sa = train_lightgbm(
        X_tr, y_tr_latent, X_val, y_val_latent, X_eval, label="LightGBM-StockoutAware"
    )

    # Export Feature Importance from Stockout-Aware LightGBM
    fi_df = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_gain": lgb_sa_model.booster_.feature_importance(importance_type="gain"),
        "importance_split": lgb_sa_model.booster_.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False)
    fi_df["importance_gain_pct"] = (fi_df["importance_gain"] / fi_df["importance_gain"].sum() * 100.0).round(3)
    fi_df.to_csv(METRICS_DIR / "feature_importance.csv", index=False)

    # 3. XGBoost (Stockout-Aware Latent Demand)
    val_xgb, eval_xgb, _, t_xgb = train_xgboost(
        X_tr, y_tr_latent, X_val, y_val_latent, X_eval
    )

    # 4. PyTorch Deep Learning (Entity Embeddings + Residual MLP)
    num_cols = [c for c in FEATURE_COLUMNS if c not in EMBED_COLS]
    val_dl, eval_dl, dl_history, t_dl = train_pytorch_deepnet(tr_df, val_df, eval_df, num_cols=num_cols)
    pd.DataFrame(dl_history).to_csv(METRICS_DIR / "pytorch_training_history.csv", index=False)

    # 5. StockLens Hybrid Ensemble (LightGBM + XGBoost + PyTorch DeepNet)
    weights = optimize_ensemble_weights(y_val_latent, [val_lgb_sa, val_xgb, val_dl])
    w_lgb, w_xgb, w_dl = [round(float(w), 4) for w in weights]
    print(f"[ENSEMBLE] Optimal weights -> LightGBM: {w_lgb}, XGBoost: {w_xgb}, PyTorch DeepNet: {w_dl}")
    eval_hybrid = w_lgb * eval_lgb_sa + w_xgb * eval_xgb + w_dl * eval_dl

    # Collect all model predictions
    model_preds = {
        "LightGBM (Naive Raw Sales)": ("sale_amount_clean", eval_lgb_naive, t_lgb_naive),
        "LightGBM (Stockout-Aware)": ("recovered_demand", eval_lgb_sa, t_lgb_sa),
        "XGBoost (Stockout-Aware)": ("recovered_demand", eval_xgb, t_xgb),
        "PyTorch DeepNet (Entity-Emb ResNet)": ("recovered_demand", eval_dl, t_dl),
        "StockLens Hybrid Ensemble (LGB+XGB+DL)": ("recovered_demand", eval_hybrid, round(t_lgb_sa + t_xgb + t_dl, 2)),
    }

    # Include Spark MLlib GBT if already trained
    spark_preds_path = PROCESSED_DATA_DIR / "preds_spark_gbt.parquet"
    spark_json_path = METRICS_DIR / "spark_mllib_results.json"
    if spark_preds_path.exists() and spark_json_path.exists():
        spark_pdf = pd.read_parquet(spark_preds_path)
        spark_pdf["dt"] = pd.to_datetime(spark_pdf["dt"])
        merged_spark = eval_df[["store_id", "product_id", "dt"]].merge(
            spark_pdf[["store_id", "product_id", "dt", "pred_spark_gbt"]],
            on=["store_id", "product_id", "dt"],
            how="left",
        )
        with open(spark_json_path, "r", encoding="utf-8") as f:
            spark_meta = json.load(f)
        model_preds["Spark MLlib GBT (Distributed)"] = (
            "recovered_demand",
            merged_spark["pred_spark_gbt"].fillna(pd.Series(eval_lgb_sa, index=merged_spark.index)).values,
            spark_meta["runtime_seconds"],
        )

    # Evaluate every model on BOTH: (A) All 350k Eval Latent Demand, (B) Uncensored In-Stock Ground Truth
    rows_comp = []
    rows_biz = []
    for name, (target, preds, runtime_s) in model_preds.items():
        m_latent = regression_metrics(y_eval_latent, preds)
        m_instock = regression_metrics(y_eval_raw[in_stock_mask], preds[in_stock_mask])
        biz = compute_supermarket_business_impact(y_eval_latent, preds)

        rows_comp.append({
            "model": name,
            "training_target": target,
            "runtime_sec": runtime_s,
            "latent_rmse": m_latent["rmse"],
            "latent_mae": m_latent["mae"],
            "latent_wape_pct": m_latent["wape_pct"],
            "latent_r2": m_latent["r2"],
            "latent_bias_pct": m_latent["bias_pct"],
            "instock_rmse": m_instock["rmse"],
            "instock_mae": m_instock["mae"],
            "instock_wape_pct": m_instock["wape_pct"],
            "instock_r2": m_instock["r2"],
            "instock_bias_pct": m_instock["bias_pct"],
        })
        rows_biz.append({"model": name, **biz})

    comp_df = pd.DataFrame(rows_comp).sort_values("latent_wape_pct")
    biz_df = pd.DataFrame(rows_biz).sort_values("total_mismatch_cost_million_idr")

    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)
    biz_df.to_csv(METRICS_DIR / "business_impact.csv", index=False)

    summary_payload = {
        "ensemble_weights": {"lightgbm": w_lgb, "xgboost": w_xgb, "pytorch_deepnet": w_dl},
        "eval_total_rows": int(len(eval_df)),
        "eval_instock_rows": int(in_stock_mask.sum()),
        "models": comp_df.to_dict(orient="records"),
        "business_impact": biz_df.to_dict(orient="records"),
    }
    with open(METRICS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Save compact predictions table for visualization & Streamlit interactive simulator
    pred_out = eval_df[[
        "city_id", "store_id", "first_category_id", "product_id", "dt",
        "is_stockout", "stock_hour6_22_cnt", "discount_pct", "activity_flag",
        "holiday_flag", "avg_temperature", "precpt", "sale_amount_clean", "recovered_demand",
    ]].copy()
    pred_out["pred_lgb_naive"] = eval_lgb_naive.astype(np.float32)
    pred_out["pred_lgb_sa"] = eval_lgb_sa.astype(np.float32)
    pred_out["pred_xgb"] = eval_xgb.astype(np.float32)
    pred_out["pred_pytorch"] = eval_dl.astype(np.float32)
    pred_out["pred_hybrid"] = eval_hybrid.astype(np.float32)
    if "Spark MLlib GBT (Distributed)" in model_preds:
        pred_out["pred_spark_gbt"] = model_preds["Spark MLlib GBT (Distributed)"][1].astype(np.float32)

    pred_out.to_parquet(PROCESSED_DATA_DIR / "eval_predictions.parquet", index=False)

    # Also save a compact city-day forecast summary CSV (< 50 KB) for GitHub & Streamlit fallback
    city_day_fc = pred_out.groupby(["city_id", "dt"], as_index=False).agg(
        observed_sales=("sale_amount_clean", "sum"),
        recovered_demand=("recovered_demand", "sum"),
        pred_naive=("pred_lgb_naive", "sum"),
        pred_hybrid=("pred_hybrid", "sum"),
        pred_pytorch=("pred_pytorch", "sum"),
        stockout_rate=("is_stockout", "mean"),
    )
    city_day_fc.to_csv(METRICS_DIR / "eval_city_daily_forecasts.csv", index=False)

    print("\n================ MODEL BENCHMARK SUMMARY ================")
    print(comp_df[["model", "latent_wape_pct", "latent_rmse", "latent_r2", "latent_bias_pct", "instock_wape_pct"]].to_string(index=False))
    print("\n============= SUPERMARKET BUSINESS IMPACT (7 DAYS) =============")
    print(biz_df[["model", "waste_cost_million_idr", "lost_margin_million_idr", "total_mismatch_cost_million_idr", "fill_rate_pct"]].to_string(index=False))


if __name__ == "__main__":
    run_training_benchmark()
