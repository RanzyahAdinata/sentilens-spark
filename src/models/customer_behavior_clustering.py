"""Unsupervised AI (K-Means Clustering) & Per-Platform Customer Behavior Profiling.

Identifies distinct Indonesian e-commerce customer behavior personas across Shopee,
Tokopedia, Lazada, and Blibli from 120,609 Spark-cleaned reviews.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import (
    ASPECT_KEYWORDS,
    METRICS_DIR,
    RANDOM_SEED,
    SPARK_ANALYTICS_DIR,
    SPARK_TEST_PATH,
    SPARK_TRAIN_PATH,
)

ASPECT_NAMES = list(ASPECT_KEYWORDS.keys())


def run_customer_behavior_analysis() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [
        "platform", "rating", "sentiment_label", "word_count",
        "has_exclamation", "upper_ratio", "thumbs_up",
        "asp_0", "asp_1", "asp_2", "asp_3", "asp_4", "asp_5",
    ]
    df = pd.concat(
        [
            pq.read_table(SPARK_TRAIN_PATH, columns=cols).to_pandas(),
            pq.read_table(SPARK_TEST_PATH, columns=cols).to_pandas(),
        ],
        ignore_index=True,
    )
    print(f"[BEHAVIOR] Analyzing {len(df):,} clean reviews across 4 Indonesian e-commerce platforms...")

    # 1. Per-Platform Behavioral Profile (Writing length, anger intensity, top praise vs top complaint)
    prof_rows = []
    for plat, g in df.groupby("platform"):
        avg_words_neg = g.loc[g["sentiment_label"] == "Negatif", "word_count"].mean()
        avg_words_pos = g.loc[g["sentiment_label"] == "Positif", "word_count"].mean()
        excl_neg_pct = g.loc[g["sentiment_label"] == "Negatif", "has_exclamation"].mean() * 100.0
        excl_pos_pct = g.loc[g["sentiment_label"] == "Positif", "has_exclamation"].mean() * 100.0
        avg_helpful_neg = g.loc[g["sentiment_label"] == "Negatif", "thumbs_up"].mean()

        # Find dominant complaint aspect & dominant praise aspect for this platform
        neg_counts = {ASPECT_NAMES[i]: int(g.loc[g["sentiment_label"] == "Negatif", f"asp_{i}"].sum()) for i in range(6)}
        pos_counts = {ASPECT_NAMES[i]: int(g.loc[g["sentiment_label"] == "Positif", f"asp_{i}"].sum()) for i in range(6)}
        top_complaint = max(neg_counts, key=neg_counts.get)
        top_praise = max(pos_counts, key=pos_counts.get)

        prof_rows.append({
            "platform": plat,
            "total_reviews": int(len(g)),
            "avg_words_negatif": round(float(avg_words_neg), 1),
            "avg_words_positif": round(float(avg_words_pos), 1),
            "rasio_panjang_keluhan": round(float(avg_words_neg / max(avg_words_pos, 1.0)), 2),
            "emosi_tanda_seru_neg_pct": round(float(excl_neg_pct), 1),
            "emosi_tanda_seru_pos_pct": round(float(excl_pos_pct), 1),
            "avg_dukungan_keluhan": round(float(avg_helpful_neg), 2),
            "pemicu_keluhan_utama": top_complaint,
            "pemicu_pujian_utama": top_praise,
        })

    prof_df = pd.DataFrame(prof_rows).sort_values("total_reviews", ascending=False)
    prof_df.to_csv(SPARK_ANALYTICS_DIR / "platform_behavior_profile.csv", index=False)
    prof_df.to_csv(METRICS_DIR / "analytics" / "platform_behavior_profile.csv", index=False)

    # 2. Unsupervised AI: K-Means Customer Behavior Segmentation (4 Distinct Personas)
    feat_cols = ["rating", "word_count", "has_exclamation", "asp_0", "asp_1", "asp_2", "asp_3", "asp_4", "asp_5"]
    X = df[feat_cols].copy()
    X["word_count"] = np.log1p(X["word_count"])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values.astype(np.float32))

    kmeans = MiniBatchKMeans(n_clusters=4, random_state=RANDOM_SEED, batch_size=4096, n_init=10)
    df["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Automatically assign clear, human-readable Indonesian Persona names based on cluster centroids
    c_stats = df.groupby("cluster_id").agg(
        n=("rating", "count"),
        avg_rating=("rating", "mean"),
        avg_words=("word_count", "mean"),
        asp_pengiriman=("asp_0", "mean"),
        asp_produk=("asp_1", "mean"),
        asp_aplikasi=("asp_2", "mean"),
        asp_refund=("asp_3", "mean"),
    )

    # Deterministic persona naming from cluster properties
    remaining = set(c_stats.index.tolist())
    persona_map: dict[int, str] = {}

    # Highest rating -> Pelanggan Puas & Singkat (Promoter)
    c_happy = int(c_stats.loc[list(remaining), "avg_rating"].idxmax())
    persona_map[c_happy] = "😊 Promoter Puas & Loyal"
    remaining.remove(c_happy)

    # Among remaining, highest asp_refund or lowest rating + longest words -> Pelanggan Kritis / Keluhan Berat
    c_app = int(c_stats.loc[list(remaining), "asp_aplikasi"].idxmax())
    persona_map[c_app] = "📱 Pengeluh Teknis & Aplikasi"
    remaining.remove(c_app)

    c_deliv = int(c_stats.loc[list(remaining), "asp_pengiriman"].idxmax())
    persona_map[c_deliv] = "🚚 Pengeluh Pengiriman & Layanan"
    remaining.remove(c_deliv)

    for r in remaining:
        if c_stats.loc[r, "avg_rating"] >= 3.5:
            persona_map[int(r)] = "📦 Pembeli Fokus Kualitas Produk"
        else:
            persona_map[int(r)] = "💳 Pengeluh Transaksi & Refund"

    df["persona"] = df["cluster_id"].map(persona_map)

    # Summary per Persona (overall)
    seg_summary = df.groupby("persona", as_index=False).agg(
        total_customers=("rating", "count"),
        avg_rating=("rating", "mean"),
        avg_words=("word_count", "mean"),
        negatif_pct=("sentiment_label", lambda s: (s == "Negatif").mean() * 100.0),
        positif_pct=("sentiment_label", lambda s: (s == "Positif").mean() * 100.0),
    )
    seg_summary["share_pct"] = (seg_summary["total_customers"] / len(df) * 100.0).round(1)
    seg_summary["avg_rating"] = seg_summary["avg_rating"].round(2)
    seg_summary["avg_words"] = seg_summary["avg_words"].round(1)
    seg_summary["negatif_pct"] = seg_summary["negatif_pct"].round(1)
    seg_summary["positif_pct"] = seg_summary["positif_pct"].round(1)
    seg_summary = seg_summary.sort_values("total_customers", ascending=False)
    seg_summary.to_csv(SPARK_ANALYTICS_DIR / "customer_personas_summary.csv", index=False)
    seg_summary.to_csv(METRICS_DIR / "analytics" / "customer_personas_summary.csv", index=False)

    # Persona distribution PER PLATFORM (Shopee, Tokopedia, Lazada, Blibli)
    plat_seg = (
        df.groupby(["platform", "persona"], as_index=False)["rating"]
        .count()
        .rename(columns={"rating": "count"})
    )
    plat_tot = df.groupby("platform")["rating"].count().to_dict()
    plat_seg["share_pct"] = plat_seg.apply(lambda r: round(r["count"] / plat_tot[r["platform"]] * 100.0, 1), axis=1)
    plat_seg.to_csv(SPARK_ANALYTICS_DIR / "platform_persona_distribution.csv", index=False)
    plat_seg.to_csv(METRICS_DIR / "analytics" / "platform_persona_distribution.csv", index=False)

    print("\n=== PROFIL PERILAKU PELANGGAN PER E-COMMERCE ===")
    print(prof_df[["platform", "avg_words_negatif", "avg_words_positif", "rasio_panjang_keluhan", "pemicu_keluhan_utama", "pemicu_pujian_utama"]].to_string(index=False))
    print("\n=== 4 PERSONA PERILAKU PELANGGAN (K-MEANS AI) ===")
    print(seg_summary[["persona", "share_pct", "avg_rating", "avg_words", "negatif_pct", "positif_pct"]].to_string(index=False))
    print("\n=== DISTRIBUSI PERSONA PER E-COMMERCE (%) ===")
    print(plat_seg.pivot(index="platform", columns="persona", values="share_pct").to_string())
    return prof_df, seg_summary


if __name__ == "__main__":
    run_customer_behavior_analysis()
