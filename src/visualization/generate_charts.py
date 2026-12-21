"""Generate 8 ultra-clear, publication-quality charts with REAL Supermarket Product & City names."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import FIGURES_DIR, METRICS_DIR, SPARK_ANALYTICS_DIR

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
    "axes.edgecolor": "#D5DBE5",
    "axes.grid": True,
    "grid.color": "#E6EBF2",
    "grid.linestyle": "--",
    "grid.alpha": 0.75,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E0E6EE",
})

PALETTE = {
    "primary": "#1B4F72",
    "teal": "#16A085",
    "accent": "#E67E22",
    "red": "#C0392B",
    "purple": "#7D3C98",
    "slate": "#5D6D7E",
}


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[CHART] Saved {out.name}")


def plot_01_top_products_future_forecast() -> None:
    """THE HERO CHART: Top 12 Real Supermarket Products forecasted for the next 16 days."""
    df = pd.read_csv(METRICS_DIR / "future_product_summary.csv").head(12).iloc[::-1]
    labels = [f"{r['product_name_id']}\n({r['family']})" for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    y = np.arange(len(df))
    colors = [
        PALETTE["accent"] if c >= 5 else (PALETTE["teal"] if c > -5 else PALETTE["slate"])
        for c in df["change_vs_prev_16d_pct"]
    ]
    ax.barh(y, df["future_16d_forecast"] / 1e3, color=colors, alpha=0.92)
    for i, (val, chg) in enumerate(zip(df["future_16d_forecast"] / 1e3, df["change_vs_prev_16d_pct"])):
        ax.text(val + 40, i, f"{val:,.0f} ribu unit ({chg:+.1f}%)", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Perkiraan Total Permintaan 16 Hari ke Depan (Ribu Unit)")
    ax.set_xlim(0, (df["future_16d_forecast"].max() / 1e3) * 1.32)
    ax.set_title("Top 12 Produk Supermarket Paling Dicari 16 Hari ke Depan (16–31 Agustus 2017)")
    fig.tight_layout()
    save_fig(fig, "01_top_products_future_forecast.png")


def plot_02_multi_city_demand() -> None:
    """Multi-Region Analysis across Top 15 Real Cities."""
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "city_summary.csv").head(15).iloc[::-1]
    labels = [f"{r['city']} ({int(r['n_stores'])} toko)" for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    y = np.arange(len(df))
    ax.barh(y, df["total_sales_units"] / 1e6, color=PALETTE["primary"], alpha=0.9)
    for i, val in enumerate(df["total_sales_units"] / 1e6):
        ax.text(val + 6, i, f"{val:,.1f} Juta unit", va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Total Volume Penjualan Historis (Juta Unit)")
    ax.set_xlim(0, (df["total_sales_units"].max() / 1e6) * 1.22)
    ax.set_title("Sebaran Permintaan Supermarket di 15 Wilayah Kota Terbesar (Data 3 Juta Baris)")
    fig.tight_layout()
    save_fig(fig, "02_multi_city_demand.png")


def plot_03_monthly_trend_and_shopping_habits() -> None:
    """2-panel EDA: Monthly Growth Trend + Day-of-Week & Payday Shopping Habits."""
    mon = pd.read_csv(SPARK_ANALYTICS_DIR / "monthly_trend.csv")
    mon = mon[mon["year_month"] < "2017-08"]  # exclude partial Aug 2017
    dow = pd.read_csv(SPARK_ANALYTICS_DIR / "dow_pattern.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.4, 1]})

    ax1.plot(range(len(mon)), mon["total_sales_units"] / 1e6, color=PALETTE["primary"], lw=2.3, marker="o", markersize=3.5)
    ticks = list(range(0, len(mon), 6))
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([mon["year_month"].iloc[i] for i in ticks], rotation=30, ha="right")
    ax1.set_ylabel("Total Penjualan Bulanan (Juta Unit)")
    ax1.set_title("Tren Pertumbuhan Permintaan Supermarket (2013–2017)")

    bar_colors = [PALETTE["accent"] if d in ("Sabtu", "Minggu") else PALETTE["teal"] for d in dow["day_name"]]
    ax2.bar(dow["day_name"], dow["avg_daily_total_units"] / 1e3, color=bar_colors, alpha=0.9)
    for i, v in enumerate(dow["avg_daily_total_units"] / 1e3):
        ax2.text(i, v + 15, f"{v:,.0f}k", ha="center", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Rata-rata Permintaan Harian (Ribu Unit)")
    ax2.set_title("Pola Belanja Harian: Lonjakan Akhir Pekan (Sabtu & Minggu)")
    ax2.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    save_fig(fig, "03_monthly_trend_and_shopping_habits.png")


def plot_04_model_comparison_benchmark() -> None:
    """Compare all 6 AI models on WAPE % (lower better) and R2 (higher better)."""
    df = pd.read_csv(METRICS_DIR / "model_comparison.csv").sort_values("wape_pct", ascending=True)
    short = [m.replace(" (Distributed)", "\n(Distributed)").replace(" (Entity-Emb ResNet)", "\n(ResNet-MLP)").replace(" (LGB+XGB+DL)", "\n(LGB+XGB+DL)") for m in df["model"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    y = np.arange(len(df))
    colors = [
        PALETTE["teal"] if "Hybrid" in m else (PALETTE["red"] if "Cara Lama" in m else PALETTE["primary"])
        for m in df["model"]
    ]

    ax1.barh(y, df["wape_pct"], color=colors, alpha=0.92)
    for i, (w, rmsle) in enumerate(zip(df["wape_pct"], df["rmsle"])):
        ax1.text(w + 0.35, i, f"{w:.2f}% | RMSLE: {rmsle:.3f}", va="center", fontsize=9, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short)
    ax1.invert_yaxis()
    ax1.set_xlabel("Tingkat Kesalahan Prediksi / WAPE % (Makin Kecil Makin Akurat)")
    ax1.set_xlim(0, df["wape_pct"].max() * 1.45)
    ax1.set_title("Perbandingan Akurasi 6 Model AI (Uji 16 Hari Out-of-Sample)")

    ax2.barh(y, df["r2"] * 100.0, color=colors, alpha=0.88)
    for i, r2p in enumerate(df["r2"] * 100.0):
        ax2.text(r2p + 0.6, i, f"{r2p:.1f}%", va="center", fontsize=9.2, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Tingkat Kemiripan dengan Kenyataan / R² % (Makin Tinggi Makin Baik)")
    ax2.set_xlim(max(df["r2"].min() * 100 - 10, 60), 104)
    ax2.set_title("Seberapa Baik Model Menangkap Pola Belanja Asli (R² %)")

    fig.tight_layout()
    save_fig(fig, "04_model_comparison_benchmark.png")


def plot_05_feature_importance_and_dl_curve() -> None:
    fi = pd.read_csv(METRICS_DIR / "feature_importance.csv").head(12).iloc[::-1]
    hist = pd.read_csv(METRICS_DIR / "pytorch_training_history.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    ax1.barh(fi["feature"], fi["importance_gain_pct"], color=PALETTE["primary"], alpha=0.9)
    for i, v in enumerate(fi["importance_gain_pct"]):
        ax1.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8.6)
    ax1.set_xlabel("Pengaruh Fitur / Gain (%)")
    ax1.set_xlim(0, fi["importance_gain_pct"].max() * 1.22)
    ax1.set_title("12 Faktor Paling Menentukan Permintaan Supermarket")

    ax2.plot(hist["epoch"], hist["train_mse_log"], marker="o", lw=2.2, color=PALETTE["primary"], label="Train Loss (log1p MSE)")
    ax2.plot(hist["epoch"], hist["val_mse_log"], marker="s", lw=2.2, color=PALETTE["accent"], label="Validation Loss (log1p MSE)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Kurva Belajar PyTorch DeepNet (Entity-Embedding ResNet)")
    ax2.legend(fontsize=9.5)

    fig.tight_layout()
    save_fig(fig, "05_feature_importance_and_dl_curve.png")


def plot_06_validation_named_products() -> None:
    """Validation 16-Day Forecast vs Actual for 4 Famous Supermarket Product Categories."""
    df = pd.read_csv(METRICS_DIR / "val_product_daily_forecasts.csv", parse_dates=["dt"])
    target_fams = ["GROCERY I", "BEVERAGES", "PRODUCE", "DAIRY"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 7.8), sharex=True)
    for ax, fam in zip(axes.flat, target_fams):
        sub = df[df["family"] == fam].sort_values("dt")
        indo = sub["product_name_id"].iloc[0]
        w_hyb = np.sum(np.abs(sub["pred_hybrid"] - sub["actual_sales"])) / (np.sum(sub["actual_sales"]) + 1e-9) * 100
        w_nai = np.sum(np.abs(sub["pred_naive"] - sub["actual_sales"])) / (np.sum(sub["actual_sales"]) + 1e-9) * 100

        ax.plot(sub["dt"], sub["actual_sales"] / 1e3, marker="o", lw=2.3, color="#1C2833", label="Penjualan Aktual")
        ax.plot(sub["dt"], sub["pred_hybrid"] / 1e3, marker="s", lw=2.1, color=PALETTE["teal"], label=f"StockLens AI (Error {w_hyb:.1f}%)")
        ax.plot(sub["dt"], sub["pred_naive"] / 1e3, marker="^", lw=1.7, linestyle="--", color=PALETTE["red"], label=f"Cara Lama (Error {w_nai:.1f}%)")
        ax.set_title(f"{indo} ({fam}) — Uji Akurasi 16 Hari")
        ax.set_ylabel("Permintaan Harian (Ribu Unit)")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8.3, loc="best")

    fig.suptitle("Bukti Akurasi Prediksi 16 Hari pada 4 Kategori Produk Utama Supermarket", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "06_validation_named_products.png")


def plot_07_true_future_named_products() -> None:
    """TRUE FUTURE 16-DAY FORECAST (2017-08-16..31) for 4 Real Supermarket Products."""
    val_df = pd.read_csv(METRICS_DIR / "val_product_daily_forecasts.csv", parse_dates=["dt"])
    fut_df = pd.read_csv(METRICS_DIR / "future_product_daily.csv", parse_dates=["dt"])
    target_fams = ["GROCERY I", "PRODUCE", "DAIRY", "BREAD/BAKERY"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 7.8), sharex=True)
    for ax, fam in zip(axes.flat, target_fams):
        v = val_df[val_df["family"] == fam].sort_values("dt")
        f = fut_df[fut_df["family"] == fam].sort_values("dt")
        indo = f["product_name_id"].iloc[0]

        ax.plot(v["dt"], v["actual_sales"] / 1e3, lw=2.0, color="#1C2833", label="Aktual 16 Hari Terakhir")
        ax.plot(f["dt"], f["forecast_units"] / 1e3, marker="o", lw=2.4, color=PALETTE["teal"], label="Prediksi Masa Depan (AI StockLens)")
        ax.axvline(f["dt"].min(), color=PALETTE["accent"], linestyle=":", lw=1.8, label="Batas Hari Ini → Masa Depan")
        ax.fill_between(f["dt"], (f["forecast_units"] * 0.92) / 1e3, (f["forecast_units"] * 1.08) / 1e3, color=PALETTE["teal"], alpha=0.15)
        ax.set_title(f"{indo} ({fam}) — Proyeksi 16–31 Agt 2017")
        ax.set_ylabel("Permintaan Harian (Ribu Unit)")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8.2, loc="best")

    fig.suptitle("Prediksi Permintaan Masa Depan (16 Hari ke Depan) untuk Produk Nyata Supermarket", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "07_true_future_named_products.png")


def plot_08_supermarket_business_impact() -> None:
    """Supermarket 16-Day Inventory Cost Savings in Billion IDR."""
    df = pd.read_csv(METRICS_DIR / "business_impact.csv").sort_values("total_mismatch_cost_billion_idr", ascending=True)
    short = [m.replace(" (Distributed)", "\n(Distributed)").replace(" (Entity-Emb ResNet)", "\n(ResNet-MLP)").replace(" (LGB+XGB+DL)", "\n(LGB+XGB+DL)") for m in df["model"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    y = np.arange(len(df))

    ax1.barh(y, df["overstock_cost_billion_idr"], color=PALETTE["accent"], label="Biaya Overstock / Barang Sisa (Miliar Rp)")
    ax1.barh(y, df["lost_margin_billion_idr"], left=df["overstock_cost_billion_idr"], color=PALETTE["red"], alpha=0.85, label="Untung Hilang / Rak Kosong (Miliar Rp)")
    for i, tot in enumerate(df["total_mismatch_cost_billion_idr"]):
        ax1.text(tot + 0.15, i, f"Rp {tot:,.2f}M", va="center", fontsize=9, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total Kerugian Salah Stok 16 Hari (Miliar Rp) — Makin Pendek Makin Hemat")
    ax1.set_xlim(0, df["total_mismatch_cost_billion_idr"].max() * 1.25)
    ax1.set_title("Simulasi Kerugian Inventori Supermarket (54 Cabang · 22 Kota)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.8)

    fill_colors = [PALETTE["teal"] if "Hybrid" in m else (PALETTE["red"] if "Cara Lama" in m else PALETTE["primary"]) for m in df["model"]]
    ax2.barh(y, df["fill_rate_pct"], color=fill_colors, alpha=0.9)
    for i, fr in enumerate(df["fill_rate_pct"]):
        ax2.text(fr + 0.3, i, f"{fr:.2f}%", va="center", fontsize=9, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Tingkat Pemenuhan Permintaan / Fill Rate (%)")
    ax2.set_xlim(max(df["fill_rate_pct"].min() - 6, 70), 100)
    ax2.set_title("Ketersediaan Produk di Rak Supermarket (%)")

    fig.tight_layout()
    save_fig(fig, "08_supermarket_business_impact.png")


def generate_all_charts() -> None:
    print("[VIZ] Generating 8 publication-quality supermarket charts...")
    plot_01_top_products_future_forecast()
    plot_02_multi_city_demand()
    plot_03_monthly_trend_and_shopping_habits()
    plot_04_model_comparison_benchmark()
    plot_05_feature_importance_and_dl_curve()
    plot_06_validation_named_products()
    plot_07_true_future_named_products()
    plot_08_supermarket_business_impact()
    print(f"[VIZ] All 8 figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_charts()
