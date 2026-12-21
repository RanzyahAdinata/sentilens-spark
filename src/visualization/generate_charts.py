"""Generate 8 ultra-clear, publication-quality Indonesian E-Commerce Sentiment & Behavior charts."""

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
    "pos": "#16A085",
    "neu": "#F39C12",
    "neg": "#C0392B",
    "primary": "#1B4F72",
    "slate": "#5D6D7E",
}


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[CHART] Saved {out.name}")


def plot_01_platform_sentiment_comparison() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "platform_summary.csv").sort_values("positif_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    y = np.arange(len(df))
    ax.barh(y, df["positif_pct"], color=PALETTE["pos"], label="Positif (Rating 4–5)")
    ax.barh(y, df["netral_pct"], left=df["positif_pct"], color=PALETTE["neu"], label="Netral (Rating 3)")
    ax.barh(y, df["negatif_pct"], left=df["positif_pct"] + df["netral_pct"], color=PALETTE["neg"], label="Negatif (Rating 1–2)")

    for i, r in df.reset_index(drop=True).iterrows():
        ax.text(r["positif_pct"] / 2, i, f"{r['positif_pct']:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9.5)
        ax.text(r["positif_pct"] + r["netral_pct"] + r["negatif_pct"] / 2, i, f"{r['negatif_pct']:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9.5)
        ax.text(101.2, i, f"★ {r['avg_rating']:.2f} ({int(r['total_reviews']):,} ulasan)", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(df["platform"], fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 126)
    ax.set_xlabel("Proporsi Sentimen Pelanggan (%)")
    ax.set_title("Perbandingan Sentimen Pelanggan 4 E-Commerce Terbesar Indonesia (Update Des 2026)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3, fontsize=9.5)
    fig.tight_layout()
    save_fig(fig, "01_platform_sentiment_comparison.png")


def plot_02_six_aspect_complaints() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "aspect_summary.csv").sort_values("neg_cnt", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(df))
    ax1.barh(y, df["neg_cnt"] / 1e3, color=PALETTE["neg"], alpha=0.88, label="Keluhan / Sentimen Negatif (ribu)")
    ax1.barh(y, df["pos_cnt"] / 1e3, left=df["neg_cnt"] / 1e3, color=PALETTE["pos"], alpha=0.88, label="Pujian / Sentimen Positif (ribu)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["aspect"], fontsize=10, fontweight="bold")
    ax1.set_xlabel("Jumlah Ulasan yang Membahas Aspek Ini (Ribu Ulasan)")
    ax1.set_title("6 Topik Utama yang Paling Sering Dibahas Pembeli Indonesia")
    ax1.legend(loc="lower right", fontsize=8.8)

    bar_c = [PALETTE["neg"] if v >= 55 else PALETTE["neu"] for v in df["negatif_pct"]]
    ax2.barh(y, df["negatif_pct"], color=bar_c, alpha=0.9)
    for i, v in enumerate(df["negatif_pct"]):
        ax2.text(v + 1.0, i, f"{v:.1f}% Negatif", va="center", fontsize=9.2, fontweight="bold")
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Persentase Keluhan Negatif pada Aspek Tersebut (%)")
    ax2.set_title("Tingkat Kekecewaan Pelanggan per Aspek Layanan")

    fig.tight_layout()
    save_fig(fig, "02_six_aspect_complaints.png")


def plot_03_aspect_platform_heatmap() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "aspect_platform_matrix.csv")
    pivot = df.pivot_table(index="aspect", columns="platform", values="negatif_pct", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.6, ax=ax, cbar_kws={"label": "Persentase Sentimen Negatif (%)"})
    ax.set_title("Peta Panas Keluhan Pelanggan: Aspek Layanan × Platform E-Commerce (%)")
    ax.set_xlabel("Platform E-Commerce Indonesia")
    ax.set_ylabel("Aspek Layanan")
    fig.tight_layout()
    save_fig(fig, "03_aspect_platform_heatmap.png")


def plot_04_monthly_sentiment_trend_2026() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "monthly_sentiment_trend.csv")
    df = df[df["total_reviews"] >= 100].reset_index(drop=True)

    fig, ax1 = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(df))
    ax1.plot(x, df["positif_pct"], marker="o", lw=2.4, color=PALETTE["pos"], label="Sentimen Positif (%)")
    ax1.plot(x, df["negatif_pct"], marker="s", lw=2.4, color=PALETTE["neg"], label="Sentimen Negatif (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["review_month"], rotation=30, ha="right")
    ax1.set_ylabel("Proporsi Sentimen (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("Tren Bulanan Sentimen Pelanggan E-Commerce Indonesia (2025 – Desember 2026)")

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.bar(x, df["total_reviews"] / 1e3, alpha=0.18, color=PALETTE["primary"], label="Volume Ulasan (ribu)")
    ax2.set_ylabel("Jumlah Ulasan (Ribu)", color=PALETTE["primary"])

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=3, fontsize=9)
    fig.tight_layout()
    save_fig(fig, "04_monthly_sentiment_trend_2026.png")


def plot_05_top_predictive_phrases() -> None:
    df = pd.read_csv(METRICS_DIR / "top_predictive_phrases.csv")
    pos = df[df["sentiment"] == "Positif"].head(12).iloc[::-1]
    neg = df[df["sentiment"] == "Negatif"].head(12).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))
    ax1.barh(pos["phrase"], pos["weight"], color=PALETTE["pos"], alpha=0.9)
    ax1.set_title("12 Kata/Frasa Paling Kuat Menandakan Ulasan POSITIF")
    ax1.set_xlabel("Bobot Pengaruh AI (Logistic Regression)")

    ax2.barh(neg["phrase"], neg["weight"], color=PALETTE["neg"], alpha=0.9)
    ax2.set_title("12 Kata/Frasa Paling Kuat Menandakan Ulasan NEGATIF")
    ax2.set_xlabel("Bobot Pengaruh AI (Logistic Regression)")

    fig.tight_layout()
    save_fig(fig, "05_top_predictive_phrases.png")


def plot_06_model_comparison_benchmark() -> None:
    df = pd.read_csv(METRICS_DIR / "model_comparison.csv").sort_values("accuracy_pct", ascending=False)
    short = [
        m.replace(" (Distributed)", "\n(Spark Distributed)")
         .replace(" (SVM+LogReg+PyTorch)", "\n(SVM+LogReg+PyTorch)")
         .replace(" (Word-Embedding Neural Net)", "\n(Deep Learning)")
        for m in df["model"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    y = np.arange(len(df))
    colors = [
        PALETTE["pos"] if "Hybrid" in m else (PALETTE["primary"] if "Spark" not in m else "#E67E22")
        for m in df["model"]
    ]

    ax1.barh(y, df["accuracy_pct"], color=colors, alpha=0.92)
    for i, (acc, f1) in enumerate(zip(df["accuracy_pct"], df["weighted_f1_pct"])):
        ax1.text(acc + 0.4, i, f"{acc:.2f}% (F1: {f1:.2f}%)", va="center", fontsize=8.9, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short)
    ax1.invert_yaxis()
    ax1.set_xlim(50, 104)
    ax1.set_xlabel("Akurasi Uji pada 23.889 Ulasan Bahasa Indonesia (%)")
    ax1.set_title("Perbandingan Akurasi 7 Model AI (Spark MLlib + ML + Deep Learning)")

    ax2.barh(y, df["runtime_sec"], color=PALETTE["slate"], alpha=0.85)
    for i, rt in enumerate(df["runtime_sec"]):
        ax2.text(rt + 0.6, i, f"{rt:.1f} dtk", va="center", fontsize=9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlim(0, df["runtime_sec"].max() * 1.25)
    ax2.set_xlabel("Waktu Pelatihan (Detik)")
    ax2.set_title("Kecepatan Pelatihan Model")

    fig.tight_layout()
    save_fig(fig, "06_model_comparison_benchmark.png")


def plot_07_confusion_matrix_and_dl_curve() -> None:
    with open(METRICS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    cm = np.array(meta["confusion_matrix_hybrid"])
    cm_pct = cm / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100.0
    hist = pd.read_csv(METRICS_DIR / "pytorch_training_history.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    labels = ["Negatif", "Netral", "Positif"]
    annot = np.array([[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(3)] for i in range(3)])
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax1, cbar=False)
    ax1.set_xlabel("Prediksi AI SentiLens")
    ax1.set_ylabel("Sentimen Sebenarnya (Rating)")
    ax1.set_title("Confusion Matrix: SentiLens Hybrid Ensemble")

    ax2.plot(hist["epoch"], hist["test_accuracy_pct"], marker="o", lw=2.3, color=PALETTE["pos"], label="Akurasi Uji (%)")
    ax2.plot(hist["epoch"], hist["test_f1_pct"], marker="s", lw=2.3, color=PALETTE["primary"], label="Weighted F1 (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Skor (%)")
    ax2.set_title("Kurva Belajar PyTorch Deep Learning (EmbeddingBag Neural Net)")
    ax2.legend(fontsize=9.5)

    fig.tight_layout()
    save_fig(fig, "07_confusion_matrix_and_dl_curve.png")


def plot_08_top_words_overview() -> None:
    df = pd.read_csv(SPARK_ANALYTICS_DIR / "top_words_sentiment.csv")
    pos = df[df["sentiment_label"] == "Positif"].head(12).iloc[::-1]
    neg = df[df["sentiment_label"] == "Negatif"].head(12).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))
    ax1.barh(pos["word"], pos["count"] / 1e3, color=PALETTE["pos"], alpha=0.9)
    ax1.set_title("Kata Paling Sering Muncul di Ulasan POSITIF (Apache Spark)")
    ax1.set_xlabel("Frekuensi Kemunculan (Ribu Kali)")

    ax2.barh(neg["word"], neg["count"] / 1e3, color=PALETTE["neg"], alpha=0.9)
    ax2.set_title("Kata Paling Sering Muncul di Ulasan NEGATIF (Apache Spark)")
    ax2.set_xlabel("Frekuensi Kemunculan (Ribu Kali)")

    fig.tight_layout()
    save_fig(fig, "08_top_words_overview.png")


def plot_09_customer_behavior_segments() -> None:
    plat_seg = pd.read_csv(METRICS_DIR / "analytics" / "platform_persona_distribution.csv")
    prof = pd.read_csv(METRICS_DIR / "analytics" / "platform_behavior_profile.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})

    piv = plat_seg.pivot(index="platform", columns="persona", values="share_pct").fillna(0.0)
    # Strip emojis for clean matplotlib DejaVu Sans rendering
    clean_cols = [c.encode("ascii", "ignore").decode("ascii").strip() for c in piv.columns]
    piv.columns = clean_cols

    seg_colors = ["#1B4F72", "#C0392B", "#16A085", "#E67E22"]
    bottom = np.zeros(len(piv))
    x = np.arange(len(piv))
    for col, color in zip(piv.columns, seg_colors):
        vals = piv[col].values
        ax1.bar(x, vals, bottom=bottom, color=color, alpha=0.9, label=col)
        for i, v in enumerate(vals):
            if v >= 10:
                ax1.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels(piv.index, fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Proporsi Persona Pelanggan (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Segmentasi 4 Persona Perilaku Pelanggan per E-Commerce (K-Means AI)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5)

    y2 = np.arange(len(prof))
    w = 0.36
    ax2.barh(y2 - w / 2, prof["avg_words_negatif"], height=w, color=PALETTE["neg"], alpha=0.9, label="Ulasan Negatif (Rata2 Kata)")
    ax2.barh(y2 + w / 2, prof["avg_words_positif"], height=w, color=PALETTE["pos"], alpha=0.9, label="Ulasan Positif (Rata2 Kata)")
    for i, r in prof.reset_index(drop=True).iterrows():
        ax2.text(r["avg_words_negatif"] + 0.4, i - w / 2, f"{r['avg_words_negatif']:.1f} kata ({r['rasio_panjang_keluhan']:.1f}x)", va="center", fontsize=8.6, fontweight="bold")
        ax2.text(r["avg_words_positif"] + 0.4, i + w / 2, f"{r['avg_words_positif']:.1f} kata", va="center", fontsize=8.6)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(prof["platform"], fontsize=10, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, prof["avg_words_negatif"].max() * 1.48)
    ax2.set_xlabel("Rata-rata Panjang Ulasan (Jumlah Kata)")
    ax2.set_title("Pola Menulis: Pembeli Kecewa Menulis 2.3x Lebih Panjang")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, "09_customer_behavior_segments_per_platform.png")


def generate_all_charts() -> None:
    print("[VIZ] Generating 9 publication-quality Indonesian sentiment & behavior charts...")
    plot_01_platform_sentiment_comparison()
    plot_02_six_aspect_complaints()
    plot_03_aspect_platform_heatmap()
    plot_04_monthly_sentiment_trend_2026()
    plot_05_top_predictive_phrases()
    plot_06_model_comparison_benchmark()
    plot_07_confusion_matrix_and_dl_curve()
    plot_08_top_words_overview()
    plot_09_customer_behavior_segments()
    print(f"[VIZ] All 9 figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_charts()
