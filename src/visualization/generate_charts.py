"""Generate 8 publication-quality EDA, AI evaluation, and Supermarket Business Impact charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import FIGURES_DIR, METRICS_DIR, SPARK_ANALYTICS_DIR

# Clean modern executive styling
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
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E0E6EE",
})

PALETTE = {
    "primary": "#1B4F72",
    "accent": "#E67E22",
    "teal": "#16A085",
    "red": "#C0392B",
    "purple": "#7D3C98",
    "slate": "#5D6D7E",
    "light_blue": "#AED6F1",
}


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[CHART] Saved {out.name}")


def plot_01_daily_demand_vs_stockout() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "daily_trend.csv", parse_dates=["dt"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.plot(df["dt"], df["total_recovered_demand"] / 1e3, color=PALETTE["primary"], lw=2.2, label="Stockout-Recovered Latent Demand (k units)")
    ax1.plot(df["dt"], df["total_observed_sales"] / 1e3, color=PALETTE["teal"], lw=1.8, linestyle="--", label="Observed Sales (Censored by Stockout)")
    ax1.fill_between(
        df["dt"],
        df["total_observed_sales"] / 1e3,
        df["total_recovered_demand"] / 1e3,
        color=PALETTE["accent"],
        alpha=0.28,
        label="Estimated Unmet / Lost Demand Gap",
    )

    eval_start = df.loc[df["split"] == "eval", "dt"].min()
    ax1.axvline(eval_start, color=PALETTE["red"], linestyle=":", lw=1.8, label=f"Eval Split ({eval_start.date()})")
    ax1.set_title("Daily Fresh Retail Demand: Observed Sales vs. Stockout-Recovered Latent Demand (4.85M Records)")
    ax1.set_ylabel("Total Daily Volume (Thousand Units)")
    ax1.legend(loc="upper left", ncol=2, fontsize=9)

    ax2.bar(df["dt"], df["stockout_day_rate_pct"], color=PALETTE["red"], alpha=0.65, width=0.8, label="Daily Stockout Incidence (%)")
    ax2.axvline(eval_start, color=PALETTE["red"], linestyle=":", lw=1.8)
    ax2.set_ylabel("Stockout Rate (%)")
    ax2.set_xlabel("Date")
    ax2.set_ylim(0, max(df["stockout_day_rate_pct"].max() * 1.15, 50))
    ax2.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    save_fig(fig, "01_daily_demand_vs_stockout.png")


def plot_02_intraday_hourly_profile() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "hourly_profile.csv")
    fig, ax1 = plt.subplots(figsize=(12, 5.2))

    bars = ax1.bar(df["hour"], df["demand_share_pct"], color=PALETTE["primary"], alpha=0.85, label="Intraday Demand Share (%)")
    ax1.set_xlabel("Hour of Day (00:00 – 23:00)")
    ax1.set_ylabel("Share of Daily Demand (%)", color=PALETTE["primary"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["primary"])
    ax1.set_xticks(range(24))
    ax1.set_xticklabels([f"{h:02d}" for h in range(24)])

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(df["hour"], df["stockout_rate_pct"], color=PALETTE["red"], marker="o", lw=2.3, markersize=5.5, label="Hourly Stockout Probability (%)")
    ax2.set_ylabel("Hourly Out-of-Stock Rate (%)", color=PALETTE["red"])
    ax2.tick_params(axis="y", labelcolor=PALETTE["red"])

    # Highlight operating window 06:00-22:00
    ax1.axvspan(5.5, 22.5, color="#D6EAF8", alpha=0.22, zorder=0, label="Active Supermarket Window (06:00–22:00)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9.5)
    ax1.set_title("Intraday Supermarket Demand Pattern vs. Hourly Stockout Escalation")

    fig.tight_layout()
    save_fig(fig, "02_intraday_hourly_profile.png")


def plot_03_multi_city_demand_stockout() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "city_summary.csv").sort_values("total_recovered_demand", ascending=True)
    df["city_label"] = df["city_id"].apply(lambda c: f"City {int(c)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})

    y = np.arange(len(df))
    ax1.barh(y, df["total_observed_sales"] / 1e3, color=PALETTE["teal"], label="Observed Sales (k units)")
    ax1.barh(
        y,
        df["total_lost_demand"] / 1e3,
        left=df["total_observed_sales"] / 1e3,
        color=PALETTE["accent"],
        label="Estimated Lost Demand due to Stockout (k units)",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["city_label"])
    ax1.set_xlabel("Total Volume (Thousand Units)")
    ax1.set_title("Multi-City Demand Volume & Stockout Loss (18 Cities)")
    ax1.legend(loc="lower right", fontsize=9)

    colors = [PALETTE["red"] if v >= df["lost_demand_pct"].median() else PALETTE["slate"] for v in df["lost_demand_pct"]]
    ax2.barh(y, df["lost_demand_pct"], color=colors, alpha=0.88)
    for i, (pct, oos) in enumerate(zip(df["lost_demand_pct"], df["stockout_day_rate_pct"])):
        ax2.text(pct + 0.3, i, f"{pct:.1f}% (OOS: {oos:.0f}%)", va="center", fontsize=8.3)
    ax2.set_xlabel("Lost Demand Share (%)")
    ax2.set_xlim(0, df["lost_demand_pct"].max() * 1.45)
    ax2.set_title("Unmet Demand % & Daily Stockout Rate by City")

    fig.tight_layout()
    save_fig(fig, "03_multi_city_demand_stockout.png")


def plot_04_stockout_severity_and_weather_promo() -> None:
    sev = pd.read_csv(SPARK_ANALYTICS_DIR / "stockout_severity.csv")
    wp = pd.read_csv(SPARK_ANALYTICS_DIR / "weather_promo_impact.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))

    x = np.arange(len(sev))
    w = 0.38
    ax1.bar(x - w / 2, sev["avg_observed_sales"], width=w, color=PALETTE["teal"], label="Observed Sales")
    ax1.bar(x + w / 2, sev["avg_recovered_demand"], width=w, color=PALETTE["primary"], label="Recovered Latent Demand")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sev["stockout_bucket"], rotation=20, ha="right")
    ax1.set_ylabel("Avg Daily Units per Store-SKU")
    ax1.set_title("Impact of Stockout Duration on Demand Censoring")
    ax1.legend(fontsize=9)

    pivot = wp.pivot_table(
        index="weather_regime",
        columns=["day_type", "promo_status"],
        values="avg_recovered_demand",
        aggfunc="mean",
    )
    pivot.columns = [f"{d}\n({p})" for d, p in pivot.columns]
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax2, cbar_kws={"label": "Avg Recovered Demand"})
    ax2.set_title("Demand Sensitivity: Weather Regime × Holiday × Promo")
    ax2.set_xlabel("")
    ax2.set_ylabel("")

    fig.tight_layout()
    save_fig(fig, "04_stockout_severity_and_weather_promo.png")


def plot_05_model_comparison_benchmark() -> None:
    df = pd.read_csv(METRICS_DIR / "model_comparison.csv").sort_values("latent_wape_pct", ascending=True)
    short_names = [
        m.replace(" (Distributed)", "\n(Distributed)")
         .replace(" (Entity-Emb ResNet)", "\n(ResNet-MLP)")
         .replace(" (LGB+XGB+DL)", "\n(LGB+XGB+DL)")
        for m in df["model"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    y = np.arange(len(df))
    colors = [
        PALETTE["teal"] if "Hybrid" in m else (PALETTE["red"] if "Naive" in m else PALETTE["primary"])
        for m in df["model"]
    ]

    ax1.barh(y, df["latent_wape_pct"], color=colors, alpha=0.9)
    for i, (wape, rmse, r2) in enumerate(zip(df["latent_wape_pct"], df["latent_rmse"], df["latent_r2"])):
        ax1.text(wape + 0.35, i, f"{wape:.2f}% | RMSE: {rmse:.3f} | R²: {r2:.3f}", va="center", fontsize=8.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names)
    ax1.invert_yaxis()
    ax1.set_xlabel("WAPE % (Lower is Better)")
    ax1.set_xlim(0, df["latent_wape_pct"].max() * 1.48)
    ax1.set_title("AI Model Accuracy Benchmark (350,000 Eval Records)")

    bias_colors = [PALETTE["red"] if b < -5 else PALETTE["teal"] for b in df["latent_bias_pct"]]
    ax2.barh(y, df["latent_bias_pct"], color=bias_colors, alpha=0.88)
    ax2.axvline(0, color="#2C3E50", lw=1.4)
    for i, b in enumerate(df["latent_bias_pct"]):
        offset = -0.6 if b < 0 else 0.4
        ha = "right" if b < 0 else "left"
        ax2.text(b + offset, i, f"{b:+.2f}%", va="center", ha=ha, fontsize=9, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Forecast Bias % (Negative = Systematic Under-Forecasting)")
    ax2.set_xlim(min(df["latent_bias_pct"].min() * 1.35, -18), max(df["latent_bias_pct"].max() * 1.35, 8))
    ax2.set_title("Censoring Bias Diagnosis: Naive vs. Stockout-Aware Models")

    fig.tight_layout()
    save_fig(fig, "05_model_comparison_benchmark.png")


def plot_06_feature_importance_and_dl_curve() -> None:
    fi = pd.read_csv(METRICS_DIR / "feature_importance.csv").head(15).iloc[::-1]
    hist = pd.read_csv(METRICS_DIR / "pytorch_training_history.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    ax1.barh(fi["feature"], fi["importance_gain_pct"], color=PALETTE["primary"], alpha=0.9)
    for i, val in enumerate(fi["importance_gain_pct"]):
        ax1.text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=8.5)
    ax1.set_xlabel("Relative Gain Importance (%)")
    ax1.set_xlim(0, fi["importance_gain_pct"].max() * 1.2)
    ax1.set_title("Top 15 Predictive Features (LightGBM Stockout-Aware)")

    ax2.plot(hist["epoch"], hist["train_loss"], marker="o", lw=2.2, color=PALETTE["primary"], label="Train SmoothL1 Loss (log1p)")
    ax2.plot(hist["epoch"], hist["val_mse_log"], marker="s", lw=2.2, color=PALETTE["accent"], label="Validation MSE (log1p)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("PyTorch Entity-Embedding ResNet-MLP Convergence")
    ax2.legend(fontsize=9.5)

    fig.tight_layout()
    save_fig(fig, "06_feature_importance_and_dl_curve.png")


def plot_07_eval_forecast_vs_actual_cities() -> None:
    df = pd.read_csv(METRICS_DIR / "eval_city_daily_forecasts.csv", parse_dates=["dt"])
    top_cities = df.groupby("city_id")["recovered_demand"].sum().nlargest(4).index.tolist()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5), sharex=True)
    for ax, cid in zip(axes.flat, top_cities):
        sub = df[df["city_id"] == cid].sort_values("dt")
        ax.plot(sub["dt"], sub["recovered_demand"], marker="o", lw=2.2, color="#1C2833", label="Actual Recovered Demand")
        ax.plot(sub["dt"], sub["pred_hybrid"], marker="s", lw=2.0, color=PALETTE["teal"], label="StockLens Hybrid Forecast")
        ax.plot(sub["dt"], sub["pred_naive"], marker="^", lw=1.7, linestyle="--", color=PALETTE["red"], label="Naive Raw-Sales Forecast")
        ax.plot(sub["dt"], sub["observed_sales"], lw=1.4, linestyle=":", color=PALETTE["slate"], label="Censored Observed Sales")
        ax.set_title(f"City {int(cid)} — 7-Day Supermarket Demand Forecast")
        ax.set_ylabel("Daily Units")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("7-Day Out-of-Sample Forecast Comparison Across Top 4 Cities", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "07_eval_forecast_vs_actual_cities.png")


def plot_08_supermarket_business_impact() -> None:
    df = pd.read_csv(METRICS_DIR / "business_impact.csv").sort_values("total_mismatch_cost_million_idr", ascending=True)
    short_names = [
        m.replace(" (Distributed)", "\n(Distributed)")
         .replace(" (Entity-Emb ResNet)", "\n(ResNet-MLP)")
         .replace(" (LGB+XGB+DL)", "\n(LGB+XGB+DL)")
        for m in df["model"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6))
    y = np.arange(len(df))

    ax1.barh(y, df["waste_cost_million_idr"], color=PALETTE["accent"], label="Overstock / Food Waste Cost (M IDR)")
    ax1.barh(
        y,
        df["lost_margin_million_idr"],
        left=df["waste_cost_million_idr"],
        color=PALETTE["red"],
        alpha=0.85,
        label="Understock / Lost Margin (M IDR)",
    )
    for i, tot in enumerate(df["total_mismatch_cost_million_idr"]):
        ax1.text(tot + 12, i, f"Rp {tot:,.0f}M", va="center", fontsize=9, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names)
    ax1.invert_yaxis()
    ax1.set_xlabel("7-Day Total Inventory Mismatch Cost (Million IDR)")
    ax1.set_xlim(0, df["total_mismatch_cost_million_idr"].max() * 1.25)
    ax1.set_title("Supermarket Inventory Cost Simulation (Food Waste + Lost Sales)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.8)

    fill_colors = [PALETTE["teal"] if "Hybrid" in m else (PALETTE["red"] if "Naive" in m else PALETTE["primary"]) for m in df["model"]]
    ax2.barh(y, df["fill_rate_pct"], color=fill_colors, alpha=0.9)
    for i, fr in enumerate(df["fill_rate_pct"]):
        ax2.text(fr + 0.3, i, f"{fr:.2f}%", va="center", fontsize=9, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Customer Demand Fill Rate (%)")
    ax2.set_xlim(max(df["fill_rate_pct"].min() - 10, 50), 100)
    ax2.set_title("Fresh Produce Shelf Availability / Fill Rate (%)")

    fig.tight_layout()
    save_fig(fig, "08_supermarket_business_impact.png")


def plot_09_specific_product_forecasts() -> None:
    df = pd.read_csv(METRICS_DIR / "eval_product_daily_forecasts.csv", parse_dates=["dt"])
    # Pick top 4 products from 4 distinct categories for diverse retail showcase
    top4 = (
        df.groupby(["product_id", "first_category_id"], as_index=False)["recovered_demand"]
        .sum()
        .sort_values("recovered_demand", ascending=False)
        .drop_duplicates("first_category_id")
        .head(4)
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 7.8), sharex=True)
    for ax, (_, row) in zip(axes.flat, top4.iterrows()):
        pid = int(row["product_id"])
        cid = int(row["first_category_id"])
        sub = df[df["product_id"] == pid].sort_values("dt")
        n_st = int(sub["n_stores"].max())
        wape_hyb = np.sum(np.abs(sub["pred_hybrid"] - sub["recovered_demand"])) / (np.sum(sub["recovered_demand"]) + 1e-9) * 100
        wape_nai = np.sum(np.abs(sub["pred_naive"] - sub["recovered_demand"])) / (np.sum(sub["recovered_demand"]) + 1e-9) * 100

        ax.plot(sub["dt"], sub["recovered_demand"], marker="o", lw=2.3, color="#1C2833", label="Actual Recovered Demand")
        ax.plot(sub["dt"], sub["pred_hybrid"], marker="s", lw=2.1, color=PALETTE["teal"], label=f"StockLens AI (WAPE {wape_hyb:.1f}%)")
        ax.plot(sub["dt"], sub["pred_naive"], marker="^", lw=1.7, linestyle="--", color=PALETTE["red"], label=f"Naive Baseline (WAPE {wape_nai:.1f}%)")
        ax.plot(sub["dt"], sub["observed_sales"], lw=1.4, linestyle=":", color=PALETTE["slate"], label="Observed Sales (Censored)")
        ax.set_title(f"Product #{pid} (Category {cid} · {n_st} Stores) — 7-Day Forecast")
        ax.set_ylabel("Daily Demand (Units)")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8.2, loc="best")

    fig.suptitle("7-Day Future Demand Forecast for Specific Fresh Products (SKU-Level)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "09_specific_product_forecasts.png")


def generate_all_charts() -> None:
    print("[VIZ] Generating 9 publication-quality charts...")
    plot_01_daily_demand_vs_stockout()
    plot_02_intraday_hourly_profile()
    plot_03_multi_city_demand_stockout()
    plot_04_stockout_severity_and_weather_promo()
    plot_05_model_comparison_benchmark()
    plot_06_feature_importance_and_dl_curve()
    plot_07_eval_forecast_vs_actual_cities()
    plot_08_supermarket_business_impact()
    plot_09_specific_product_forecasts()
    print(f"[VIZ] All 9 figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_charts()
