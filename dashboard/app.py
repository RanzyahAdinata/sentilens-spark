"""StockLens-Spark: Dashboard Keputusan Stok Produk Segar Supermarket Modern.

Dirancang UX-friendly agar mudah dipahami oleh manajer toko, mahasiswa, maupun orang awam:
Masalah -> Solusi -> Simulasi Toko Nyata -> Pembuktian AI -> Kesimpulan Dunia Nyata.

Jalankan dengan: streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import AVG_UNIT_MARGIN_IDR, AVG_UNIT_WASTE_COST_IDR, METRICS_DIR, SPARK_ANALYTICS_DIR

st.set_page_config(
    page_title="StockLens-Spark | Asisten AI Stok Produk Segar",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean UI styling
st.markdown(
    """
    <style>
    .insight-box {
        background-color: #F0F7FF;
        border-left: 5px solid #1B4F72;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 10px 0 18px 0;
        color: #1A252F;
    }
    .conclusion-box {
        background-color: #EDFBF5;
        border-left: 5px solid #16A085;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 10px 0 18px 0;
        color: #143D33;
    }
    .warning-box {
        background-color: #FFF8EC;
        border-left: 5px solid #E67E22;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 10px 0 18px 0;
        color: #4A2E05;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_LABELS_ID = {
    "roll_mean_7d_demand": "Rata-rata Permintaan 7 Hari Terakhir",
    "roll_mean_3d_demand": "Tren Permintaan 3 Hari Terakhir",
    "roll_mean_14d_demand": "Rata-rata Permintaan 14 Hari Terakhir",
    "roll_mean_28d_demand": "Rata-rata Permintaan 1 Bulan Terakhir",
    "lag_1_demand": "Permintaan Kemarin (H-1)",
    "lag_7_demand": "Permintaan Hari yang Sama Minggu Lalu (H-7)",
    "lag_1_sale": "Penjualan Tercatat Kemarin (H-1)",
    "product_avg_demand": "Popularitas Produk (Rata-rata SKU)",
    "store_avg_demand": "Ukuran / Ramainya Cabang Toko",
    "discount_pct": "Besaran Diskon (%)",
    "discount": "Rasio Harga Setelah Diskon",
    "roll_max_7d_demand": "Puncak Permintaan 7 Hari Terakhir",
    "roll_stockout_hrs_7d": "Riwayat Jam Rak Kosong (7 Hari)",
    "roll_stockout_rate_7d": "Seberapa Sering Rak Kosong (7 Hari)",
    "demand_momentum_7v28": "Momentum Kenaikan / Penurunan Tren",
    "day_of_week": "Hari dalam Seminggu (Senin–Minggu)",
    "holiday_flag": "Hari Libur / Akhir Pekan",
    "activity_flag": "Status Promo Aktif",
    "avg_temperature": "Suhu Udara Harian",
    "precpt": "Curah Hujan Harian",
    "city_avg_demand": "Rata-rata Permintaan Wilayah Kota",
}


def _analytics_path(filename: str) -> Path:
    p1 = SPARK_ANALYTICS_DIR / filename
    if p1.exists():
        return p1
    return METRICS_DIR / "analytics" / filename


@st.cache_data
def load_dashboard_data() -> dict:
    with open(METRICS_DIR / "dataset_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(METRICS_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        model_json = json.load(f)

    sku_rec_path = METRICS_DIR / "store_sku_recommendations.csv"
    sku_rec = pd.read_csv(sku_rec_path) if sku_rec_path.exists() else pd.DataFrame()
    prod_fc_path = METRICS_DIR / "eval_product_daily_forecasts.csv"
    prod_fc = pd.read_csv(prod_fc_path, parse_dates=["dt"]) if prod_fc_path.exists() else pd.DataFrame()
    prod_prof_path = METRICS_DIR / "product_profiles.csv"
    prod_prof = pd.read_csv(prod_prof_path) if prod_prof_path.exists() else pd.DataFrame()

    return {
        "audit": audit,
        "model_json": model_json,
        "daily": pd.read_csv(_analytics_path("daily_trend.csv"), parse_dates=["dt"]),
        "hourly": pd.read_csv(_analytics_path("hourly_profile.csv")),
        "city": pd.read_csv(_analytics_path("city_summary.csv")),
        "category": pd.read_csv(_analytics_path("category_summary.csv")),
        "stockout_sev": pd.read_csv(_analytics_path("stockout_severity.csv")),
        "weather_promo": pd.read_csv(_analytics_path("weather_promo_impact.csv")),
        "model_comp": pd.read_csv(METRICS_DIR / "model_comparison.csv"),
        "business_impact": pd.read_csv(METRICS_DIR / "business_impact.csv"),
        "feature_imp": pd.read_csv(METRICS_DIR / "feature_importance.csv"),
        "dl_hist": pd.read_csv(METRICS_DIR / "pytorch_training_history.csv"),
        "city_fc": pd.read_csv(METRICS_DIR / "eval_city_daily_forecasts.csv", parse_dates=["dt"]),
        "sku_rec": sku_rec,
        "prod_fc": prod_fc,
        "prod_prof": prod_prof,
    }


def render_page_overview(data: dict) -> None:
    audit = data["audit"]
    comp = data["model_comp"]
    biz = data["business_impact"]

    best_comp = comp.sort_values("latent_wape_pct").iloc[0]
    naive_comp = comp[comp["model"].str.contains("Naive")].iloc[0]
    best_biz = biz.sort_values("total_mismatch_cost_million_idr").iloc[0]
    naive_biz = biz[biz["model"].str.contains("Naive")].iloc[0]

    weekly_saving = naive_biz["total_mismatch_cost_million_idr"] - best_biz["total_mismatch_cost_million_idr"]
    annual_saving_b = (weekly_saving * 52.0) / 1000.0
    fill_gain = best_biz["fill_rate_pct"] - naive_biz["fill_rate_pct"]

    st.title("🥬 StockLens-Spark: Asisten AI Pengatur Stok Produk Segar Supermarket")
    st.markdown(
        "#### *Membantu supermarket menentukan berapa banyak buah, sayur, & daging yang harus dipesan besok — "
        "agar rak tidak kehabisan barang, tapi juga tidak menumpuk sampai busuk.*"
    )

    # 4 KPI Utama dalam bahasa awam
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Data Transaksi Dianalisis",
        f"{audit['total_rows'] / 1e6:.2f} Juta Baris",
        f"{audit['n_cities']} Kota · {audit['n_stores']} Cabang Toko",
    )
    c2.metric(
        "Masalah Rak Kosong Ditemukan",
        f"{audit['stockout_day_rate_pct']:.1f}% Hari",
        f"Rata-rata kosong {audit['avg_stockout_hours_per_day']:.1f} jam/hari",
        delta_color="inverse",
    )
    c3.metric(
        "Penghematan Biaya Supermarket",
        f"Rp {weekly_saving:,.1f} Juta/mgg",
        f"≈ Rp {annual_saving_b:.2f} Miliar / Tahun",
    )
    c4.metric(
        "Ketersediaan Barang di Rak",
        f"{best_biz['fill_rate_pct']:.1f}%",
        f"+{fill_gain:.1f}% lebih baik dari cara lama",
    )

    st.markdown("---")
    st.subheader("🎯 Masalah Apa yang Diselesaikan Program Ini?")

    col_prob, col_sol = st.columns(2)
    with col_prob:
        st.markdown(
            """
            <div class="warning-box">
            <b>❌ Cara Lama (Masalah Nyata di Supermarket):</b><br><br>
            1. <b>Barang segar cepat busuk</b> (umur simpan hanya 1–3 hari). Kalau pesan terlalu banyak → rugi barang busuk (<i>food waste</i>).<br>
            2. <b>Rak sering kosong sebelum tutup toko</b> (terjadi pada <b>44% hari</b>!). Misal bayam habis jam 1 siang padahal banyak pembeli datang sore.<br>
            3. <b>Jebakan Data Kasir:</b> Sistem lama hanya melihat struk penjualan. Karena barang habis jam 1 siang, penjualan terlihat kecil — sistem pun <b>salah mengira barang tidak laku</b> dan besok memesan lebih sedikit lagi (kesalahan tebak <b>-30,4% lebih rendah</b>!).
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_sol:
        st.markdown(
            """
            <div class="conclusion-box">
            <b>✅ Solusi StockLens-Spark (Big Data + AI):</b><br><br>
            1. <b>Memproses 4,85 juta data dengan Apache Spark</b> secara cepat dan terdistribusi across 18 kota & 898 toko.<br>
            2. <b>Membaca Jam Rak Kosong (<i>Stockout-Aware</i>):</b> AI tahu kapan rak kosong dan menghitung berapa <b>permintaan asli pembeli</b> seandainya barang tidak habis duluan.<br>
            3. <b>Menggabungkan Cuaca, Promo, & Hari Libur:</b> Memberi <b>rekomendasi jumlah pesanan stok besok</b> yang seimbang — kesalahan prediksi turun <b>17,8%</b> dan biaya kerugian toko hemat <b>Rp 6,37 Miliar/tahun</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("🧭 Alur Kerja Program (Dari Data Kasir Menjadi Keputusan Belanja Stok)")
    s1, s2, s3, s4 = st.columns(4)
    s1.info("**Langkah 1: Data Besar (Big Data)**\n\nMengumpulkan 4,85 juta catatan penjualan, jam kosong rak, diskon, & cuaca dari 898 toko.")
    s2.info("**Langkah 2: Olah di Apache Spark**\n\nMembersihkan data & menghitung 'permintaan tersembunyi' yang hilang saat rak kosong.")
    s3.info("**Langkah 3: Prediksi Hybrid AI**\n\nMenggabungkan 3 model AI (LightGBM + PyTorch Deep Learning + XGBoost) untuk menebak permintaan besok.")
    s4.success("**Langkah 4: Aksi Nyata Toko**\n\nMenghasilkan daftar rekomendasi stok per produk & menghitung penghematan Rupiah.")

    st.markdown(
        """
        <div class="insight-box">
        <b>👉 Panduan Navigasi (Pilih menu di sebelah kiri):</b><br>
        • Ingin langsung coba <b>kegunaan nyatanya untuk manajer toko</b>? Buka menu <b>2. Rekomendasi Stok Besok (Simulasi Toko)</b>.<br>
        • Ingin tahu <b>kenapa toko sering rugi & jam berapa rak paling sering kosong</b>? Buka menu <b>3. Bedah Masalah</b>.<br>
        • Ingin melihat <b>bukti akurasi 6 model AI</b>? Buka menu <b>4. Pembuktian Akurasi AI</b>.<br>
        • Ingin melihat <b>kesimpulan akhir & apakah layak diterapkan di dunia nyata</b>? Buka menu <b>5. Kesimpulan & Dunia Nyata</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_restock_simulator(data: dict) -> None:
    st.title("🛒 Prediksi Produk Spesifik & Rekomendasi Stok Besok")
    st.markdown(
        "Halaman ini menunjukkan **kegunaan nyata program bagi manajer supermarket**: "
        "memperkirakan permintaan **produk tertentu di masa depan (7 hari ke depan)** sekaligus membantu memutuskan berapa unit yang harus dipesan."
    )

    # ---------------- BAGIAN 1: PREDIKSI PRODUK SPESIFIK (7 HARI KE DEPAN) ----------------
    prod_fc = data["prod_fc"]
    if not prod_fc.empty:
        st.subheader("📦 Bagian 1: Prediksi Permintaan Produk Spesifik (7 Hari ke Depan)")
        st.caption(
            "Pilih salah satu dari 50 produk segar terlaris di bawah ini untuk melihat perkiraan permintaannya selama 7 hari ke depan "
            "dibandingkan cara lama dan data penjualan aktual."
        )

        prod_meta = (
            prod_fc.groupby(["product_id", "first_category_id"], as_index=False)
            .agg(total_demand=("recovered_demand", "sum"), n_stores=("n_stores", "max"))
            .sort_values("total_demand", ascending=False)
        )
        prod_options = prod_meta["product_id"].tolist()
        label_map = {
            int(r["product_id"]): f"Produk #{int(r['product_id'])} (Kategori {int(r['first_category_id'])} · {int(r['n_stores'])} cabang)"
            for _, r in prod_meta.iterrows()
        }

        sel_pid = st.selectbox("Pilih Produk Tertentu:", prod_options, format_func=lambda x: label_map[int(x)])
        sub_p = prod_fc[prod_fc["product_id"] == sel_pid].sort_values("dt")

        # Kartu Profil Produk Spesifik (100% faktual dari data transaksi)
        prod_prof = data.get("prod_prof", pd.DataFrame())
        if not prod_prof.empty and (prod_prof["product_id"] == sel_pid).any():
            pr = prod_prof[prod_prof["product_id"] == sel_pid].iloc[0]
            st.markdown(
                f"""
                <div class="insight-box">
                <b>🏷️ Profil Produk #{int(sel_pid)} — {pr['velocity_tier']}</b><br>
                • <b>Hierarki Kategori:</b> Grup Manajemen <code>#{int(pr['management_group_id'])}</code> → Kategori Utama <code>#{int(pr['first_category_id'])}</code> → Sub-Kategori <code>#{int(pr['second_category_id'])}</code> → Detail <code>#{int(pr['third_category_id'])}</code><br>
                • <b>Jangkauan Distribusi:</b> Dijual di <b>{int(pr['n_cities'])} kota</b> & <b>{int(pr['n_stores'])} cabang toko</b> (rata-rata <b>{pr['avg_daily_demand_per_store']:.2f} unit/toko/hari</b>)<br>
                • <b>Kerawanan Rak Kosong:</b> {pr['stockout_risk_label']} — kosong pada <b>{pr['stockout_rate_pct']:.1f}% hari</b> (rata-rata <b>{pr['avg_stockout_hours']:.1f} jam/hari</b>)<br>
                • <b>Perilaku Promo & Lonjakan:</b> Promo aktif <b>{pr['promo_freq_pct']:.1f}% hari</b> (rata-rata diskon <b>{pr['avg_discount_pct']:.1f}%</b>) · Lonjakan Hari Libur: <b>{pr['holiday_lift_pct']:+.1f}%</b> · Pengaruh Hujan: <b>{pr['rain_lift_pct']:+.1f}%</b><br>
                <span style="font-size:0.86em; color:#5D6D7E;"><i>ℹ️ Catatan Privasi Data: Dataset asli FreshRetailNet-50K menganonimkan nama merek/produk menjadi kode SKU & hierarki kategori demi kerahasiaan komersial perusahaan. Seluruh profil perilaku di atas dihitung langsung dari 4,85 juta data transaksi asli.</i></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        tot_rec = float(sub_p["recovered_demand"].sum())
        tot_hyb = float(sub_p["pred_hybrid"].sum())
        tot_nai = float(sub_p["pred_naive"].sum())
        wape_p_hyb = float(np.sum(np.abs(sub_p["pred_hybrid"] - sub_p["recovered_demand"])) / (tot_rec + 1e-9) * 100.0)
        wape_p_nai = float(np.sum(np.abs(sub_p["pred_naive"] - sub_p["recovered_demand"])) / (tot_rec + 1e-9) * 100.0)

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Total Permintaan Asli (7 Hari)", f"{tot_rec:,.0f} unit", f"Di {int(sub_p['n_stores'].max())} cabang")
        p2.metric("Rekomendasi Stok AI StockLens", f"{tot_hyb:,.0f} unit", f"{tot_hyb - tot_nai:+,.0f} unit vs cara lama")
        p3.metric("Error Prediksi AI (Produk Ini)", f"{wape_p_hyb:.1f}%", f"{wape_p_hyb - wape_p_nai:+.1f}% vs cara lama", delta_color="inverse")
        p4.metric("Rata-rata Rak Kosong", f"{sub_p['avg_stockout_hrs'].mean():.1f} jam/hari", "Selama periode 7 hari")

        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=sub_p["dt"], y=sub_p["recovered_demand"], mode="lines+markers", name="Permintaan Asli (Target)", line=dict(color="#1C2833", width=3)))
        fig_p.add_trace(go.Scatter(x=sub_p["dt"], y=sub_p["pred_hybrid"], mode="lines+markers", name="Prediksi AI StockLens (Disarankan)", line=dict(color="#16A085", width=2.6)))
        fig_p.add_trace(go.Scatter(x=sub_p["dt"], y=sub_p["pred_naive"], mode="lines+markers", name="Prediksi Cara Lama (Sering Kurang)", line=dict(color="#C0392B", width=2, dash="dash")))
        fig_p.add_trace(go.Scatter(x=sub_p["dt"], y=sub_p["observed_sales"], mode="lines", name="Terjual Tercatat di Kasir", line=dict(color="#7F8C8D", width=1.5, dash="dot")))
        fig_p.update_layout(
            height=390,
            yaxis_title="Permintaan Harian (Unit)",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.13),
        )
        st.plotly_chart(fig_p, use_container_width=True)

        with st.expander(f"📋 Lihat Rincian Angka Harian 7 Hari untuk Produk #{int(sel_pid)}"):
            tbl_p = sub_p[["dt", "observed_sales", "recovered_demand", "pred_naive", "pred_hybrid", "avg_stockout_hrs", "promo_rate_pct"]].copy()
            tbl_p["dt"] = tbl_p["dt"].dt.strftime("%Y-%m-%d")
            st.dataframe(
                tbl_p.rename(columns={
                    "dt": "Tanggal Masa Depan",
                    "observed_sales": "Terjual Kasir",
                    "recovered_demand": "Permintaan Asli",
                    "pred_naive": "Cara Lama (Unit)",
                    "pred_hybrid": "Rekomendasi AI (Unit)",
                    "avg_stockout_hrs": "Rata2 Jam Kosong",
                    "promo_rate_pct": "Toko Promo (%)",
                }),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown(
            f"""
            <div class="conclusion-box">
            <b>💡 Kesimpulan untuk Produk #{int(sel_pid)}:</b>
            Selama 7 hari ke depan, AI StockLens merekomendasikan total pesanan <b>{tot_hyb:,.0f} unit</b>
            (kesalahan prediksi hanya <b>{wape_p_hyb:.1f}%</b>, jauh lebih akurat dibanding cara lama <b>{wape_p_nai:.1f}%</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

    # ---------------- BAGIAN 2: SIMULATOR WHAT-IF ----------------
    st.subheader("🎛️ Bagian 2: Simulator Interaktif 'Besok Harus Pesan Stok Berapa?'")
    st.caption(
        "Coba ubah kondisi toko di bawah ini (cuaca, promo, riwayat rak kosong) untuk melihat "
        "bagaimana AI StockLens menyesuaikan rekomendasi pesanan dibanding cara lama."
    )

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        avg_7d_sales = st.slider("Rata-rata terjual 7 hari terakhir (unit/hari)", 5, 200, 40, step=5)
        oos_hours_yesterday = st.slider("Kemarin rak kosong berapa jam? (06:00–22:00)", 0, 12, 4, step=1)
    with col_in2:
        weather_choice = st.selectbox("Perkiraan cuaca besok", ["☀️ Cerah / Berawan", "🌦️ Hujan Ringan", "⛈️ Hujan Deras"])
        promo_pct = st.slider("Diskon / Promo besok (%)", 0, 50, 10, step=5)
    with col_in3:
        is_holiday = st.checkbox("Besok Hari Libur / Akhir Pekan?", value=True)
        unit_margin_sim = st.number_input("Untung per unit terjual (Rp)", min_value=1000, max_value=50000, value=6500, step=500)

    # Intuitive, data-grounded simulation calibrated to our FreshRetailNet findings
    hourly = data["hourly"]
    # Estimate fraction of daily demand missed if out-of-stock for the last `oos_hours_yesterday` hours of trading (ending 22:00)
    if oos_hours_yesterday > 0:
        oos_start_hour = max(6, 22 - oos_hours_yesterday)
        missed_share = hourly.loc[(hourly["hour"] >= oos_start_hour) & (hourly["hour"] <= 21), "demand_share_pct"].sum() / 100.0
    else:
        missed_share = 0.0
    observed_share = max(1.0 - missed_share, 0.35)

    # Naive method ignores stockout & external factors -> just orders ~avg_7d_sales
    naive_order = round(avg_7d_sales * (1.0 + (0.04 if is_holiday else 0.0)))

    # StockLens AI recovers latent demand + adjusts for weather, promo, holiday
    recovered_base = avg_7d_sales / observed_share
    weather_mult = 1.0 if "Cerah" in weather_choice else (1.06 if "Ringan" in weather_choice else 1.14)
    promo_mult = 1.0 + (promo_pct / 100.0) * 0.65
    holiday_mult = 1.12 if is_holiday else 1.0

    ai_order = round(recovered_base * weather_mult * promo_mult * holiday_mult)
    extra_units = ai_order - naive_order
    protected_profit = max(extra_units, 0) * unit_margin_sim

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Pesanan Cara Lama (Hanya Lihat Struk)", f"{naive_order} unit", "Abaikan jam rak kosong")
    r2.metric("Rekomendasi AI StockLens", f"{ai_order} unit", f"{extra_units:+d} unit dibanding cara lama")
    r3.metric("Porsi Pembeli Hilang Kemarin", f"{missed_share * 100:.1f}%", f"Saat rak kosong {oos_hours_yesterday} jam", delta_color="inverse")
    r4.metric("Potensi Untung yang Diselamatkan", f"Rp {protected_profit:,.0f}", "Untuk 1 produk ini saja besok")

    reasons = []
    if oos_hours_yesterday > 0:
        reasons.append(f"kemarin rak kosong **{oos_hours_yesterday} jam** (diperkirakan {missed_share*100:.1f}% permintaan pembeli tidak terlayani)")
    if "Hujan" in weather_choice:
        reasons.append(f"cuaca **{weather_choice}** cenderung menaikkan permintaan belanja kebutuhan segar")
    if promo_pct > 0:
        reasons.append(f"ada **diskon {promo_pct}%** yang mendorong kenaikan pembelian")
    if is_holiday:
        reasons.append("besok adalah **hari libur/akhir pekan** (traffic supermarket lebih tinggi)")

    reason_text = ", ".join(reasons) if reasons else "kondisi toko stabil tanpa lonjakan cuaca/promo dan tidak ada kekosongan stok."
    st.markdown(
        f"""
        <div class="conclusion-box">
        <b>💡 Penjelasan AI untuk Manajer Toko:</b><br>
        StockLens-Spark menyarankan memesan <b>{ai_order} unit</b> (bukan {naive_order} unit seperti cara lama) karena {reason_text}.
        Jika tetap memakai cara lama, toko berisiko kehilangan potensi penjualan sekitar <b>Rp {protected_profit:,.0f}</b> hanya dari 1 produk ini dalam sehari.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- BAGIAN 3: TABEL REKOMENDASI DATA ASLI ----------------
    st.markdown("---")
    st.subheader("📋 Bagian 3: Daftar Rekomendasi Restock per Cabang & Produk (Data Nyata)")
    sku_rec = data["sku_rec"]
    if sku_rec.empty:
        st.info("Data rekomendasi tingkat toko belum tersedia.")
        return

    f1, f2, f3 = st.columns(3)
    with f1:
        city_sel = st.selectbox("Pilih Wilayah Kota:", sorted(sku_rec["city_id"].unique()), format_func=lambda x: f"Kota {int(x)}")
    sub_city = sku_rec[sku_rec["city_id"] == city_sel]
    with f2:
        date_sel = st.selectbox("Pilih Tanggal Operasional:", sorted(sub_city["dt"].unique()))
    with f3:
        aksi_options = ["Semua Status"] + sorted(sub_city["rekomendasi_aksi"].unique().tolist())
        aksi_sel = st.selectbox("Filter Prioritas Aksi:", aksi_options)

    filtered = sub_city[sub_city["dt"] == date_sel].copy()
    if aksi_sel != "Semua Status":
        filtered = filtered[filtered["rekomendasi_aksi"] == aksi_sel]

    m1, m2, m3 = st.columns(3)
    m1.metric("Produk Ditampilkan", f"{len(filtered)} SKU")
    m2.metric("Produk Rawan Kehabisan Stok", f"{(filtered['rekomendasi_aksi'].str.contains('Tambah')).sum()} SKU")
    m3.metric("Rata-rata Tambahan Stok AI", f"{filtered['selisih_ai_vs_lama'].mean():+.2f} unit/SKU")

    display_df = filtered[[
        "store_id", "product_id", "sale_amount_clean", "stock_hour6_22_cnt",
        "pred_lgb_naive", "pred_hybrid", "selisih_ai_vs_lama", "rekomendasi_aksi"
    ]].rename(columns={
        "store_id": "ID Toko",
        "product_id": "ID Produk",
        "sale_amount_clean": "Terjual Tercatat",
        "stock_hour6_22_cnt": "Jam Rak Kosong",
        "pred_lgb_naive": "Cara Lama (Unit)",
        "pred_hybrid": "Rekomendasi AI (Unit)",
        "selisih_ai_vs_lama": "Selisih AI vs Lama",
        "rekomendasi_aksi": "Aksi Disarankan",
    })
    st.dataframe(display_df.sort_values("Jam Rak Kosong", ascending=False), use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>Cara membaca tabel di atas:</b> Perhatikan baris berstatus <b>🔴 Tambah Stok (Rawan Kosong)</b>.
        Di situ terlihat produk mengalami rak kosong berjam-jam, sehingga <b>Cara Lama</b> menyarankan pesanan terlalu kecil,
        sedangkan <b>Rekomendasi AI StockLens</b> menaikkan pesanan agar stok cukup melayani pembeli keesokan harinya.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_problem_diagnosis(data: dict) -> None:
    st.title("🔍 Bedah Masalah: Kenapa Supermarket Sering Kehilangan Penjualan?")
    st.markdown(
        "Analisis berbasis **Apache Spark SQL** pada **4,85 juta baris transaksi** (97 hari, 18 kota, 898 toko). "
        "Setiap grafik di bawah dilengkapi cara membaca dan kesimpulan bisnisnya."
    )

    # 1. Daily Trend
    st.subheader("1. Seberapa Besar Permintaan Pembeli yang Hilang Setiap Hari?")
    daily = data["daily"]
    total_obs = daily["total_observed_sales"].sum()
    total_rec = daily["total_recovered_demand"].sum()
    total_lost = daily["total_lost_demand"].sum()
    lost_pct = total_lost / max(total_rec, 1.0) * 100.0

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=daily["dt"], y=daily["total_recovered_demand"], name="Permintaan Asli Pembeli (Estimasi AI)", line=dict(color="#1B4F72", width=2.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=daily["dt"], y=daily["total_observed_sales"], name="Penjualan Tercatat di Kasir",
            line=dict(color="#16A085", width=2, dash="dash"), fill="tonexty", fillcolor="rgba(230, 126, 34, 0.25)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(x=daily["dt"], y=daily["stockout_day_rate_pct"], name="% Hari Mengalami Rak Kosong", marker_color="rgba(192, 57, 43, 0.30)"),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Total Unit Harian", secondary_y=False)
    fig.update_yaxes(title_text="Persentase Rak Kosong (%)", secondary_y=True, range=[0, 80])
    fig.update_layout(height=420, hovermode="x unified", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"""
        <div class="insight-box">
        <b>💡 Cara Membaca & Kesimpulan Grafik 1:</b><br>
        Area berwarna <b>oranye di antara garis biru dan hijau</b> adalah <b>permintaan pembeli yang hilang karena barang habis di rak</b>.
        Sepanjang 97 hari, sekitar <b>{lost_pct:.1f}% dari total permintaan pasar tidak terlayani</b> akibat <i>stockout</i>.
        Inilah alasan utama kenapa supermarket butuh sistem prediksi yang memperhitungkan kekosongan rak.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Intraday + Multi-City
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("2. Jam Berapa Rak Paling Sering Kosong?")
        hourly = data["hourly"]
        peak_h = int(hourly.loc[hourly["demand_share_pct"].idxmax(), "hour"])
        worst_oos_h = int(hourly.loc[(hourly["hour"] >= 6) & (hourly["hour"] <= 22)].sort_values("stockout_rate_pct", ascending=False).iloc[0]["hour"])

        fig_h = make_subplots(specs=[[{"secondary_y": True}]])
        fig_h.add_trace(go.Bar(x=hourly["hour"], y=hourly["demand_share_pct"], name="Porsi Pembeli (%)", marker_color="#1B4F72"), secondary_y=False)
        fig_h.add_trace(go.Scatter(x=hourly["hour"], y=hourly["stockout_rate_pct"], name="Peluang Rak Kosong (%)", mode="lines+markers", line=dict(color="#C0392B", width=2.5)), secondary_y=True)
        fig_h.update_xaxes(title_text="Jam (00:00 – 23:00)")
        fig_h.update_yaxes(title_text="Porsi Belanja (%)", secondary_y=False)
        fig_h.update_yaxes(title_text="Peluang Rak Kosong (%)", secondary_y=True)
        fig_h.update_layout(height=370, legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig_h, use_container_width=True)

        st.markdown(
            f"""
            <div class="conclusion-box">
            <b>✅ Aksi Operasional:</b> Puncak belanja terjadi pukul <b>{peak_h:02d}:00 pagi</b>, sedangkan rak paling sering kosong menjelang malam (pukul <b>{worst_oos_h:02d}:00</b>).
            Supermarket sebaiknya melakukan <b>isi ulang rak (<i>mid-day restock</i>) sekitar pukul 13:00–15:00</b> sebelum jam pulang kerja!
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("3. Kota Mana yang Paling Banyak Kehilangan Pembeli?")
        city = data["city"].copy().sort_values("total_recovered_demand", ascending=False)
        city["Nama Kota"] = city["city_id"].apply(lambda c: f"Kota {int(c)}")
        top_lost_city = city.sort_values("lost_demand_pct", ascending=False).iloc[0]

        fig_c = go.Figure()
        fig_c.add_trace(go.Bar(x=city["Nama Kota"], y=city["total_observed_sales"], name="Terjual", marker_color="#16A085"))
        fig_c.add_trace(go.Bar(x=city["Nama Kota"], y=city["total_lost_demand"], name="Hilang karena Kosong", marker_color="#E67E22"))
        fig_c.update_layout(barmode="stack", height=370, yaxis_title="Total Unit", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig_c, use_container_width=True)

        st.markdown(
            f"""
            <div class="conclusion-box">
            <b>✅ Aksi Distribusi:</b> <b>Kota {int(top_lost_city['city_id'])}</b> memiliki persentase kehilangan permintaan tertinggi (<b>{top_lost_city['lost_demand_pct']:.1f}%</b>).
            Kantor pusat dapat memprioritaskan tambahan pasokan gudang ke kota-kota dengan batang oranye tertinggi terlebih dahulu.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Weather & Promo
    st.subheader("4. Apakah Hujan, Hari Libur, dan Promo Memengaruhi Permintaan?")
    wp = data["weather_promo"].copy()
    wp["Cuaca"] = wp["weather_regime"].replace({
        "Dry (<0.5mm)": "☀️ Cerah/Kering",
        "Light Rain (0.5-5mm)": "🌦️ Hujan Ringan",
        "Heavy Rain (>5mm)": "⛈️ Hujan Deras",
    })
    wp["Status Promo"] = wp["promo_status"].replace({"Promo Active": "Ada Promo", "Regular Price": "Harga Normal"})
    wp["Jenis Hari"] = wp["day_type"].replace({"Holiday/Weekend": "Libur / Akhir Pekan", "Weekday": "Hari Kerja"})

    fig_wp = px.bar(
        wp, x="Cuaca", y="avg_recovered_demand", color="Status Promo", facet_col="Jenis Hari", barmode="group",
        color_discrete_map={"Ada Promo": "#E67E22", "Harga Normal": "#1B4F72"},
        labels={"avg_recovered_demand": "Rata-rata Permintaan / Produk"}, height=380,
    )
    st.plotly_chart(fig_wp, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>💡 Kesimpulan Cuaca & Promo:</b> Kombinasi <b>Ada Promo + Hari Libur/Akhir Pekan</b> selalu mendorong lonjakan permintaan tertinggi.
        Karena itu, tim pengadaan supermarket wajib menyinkronkan jadwal promo tim marketing dan prakiraan cuaca ke dalam model AI sebelum memesan stok ke pemasok.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_ai_proof(data: dict) -> None:
    st.title("🤖 Pembuktian Akurasi AI: Kenapa StockLens Lebih Baik dari Cara Lama?")
    st.markdown(
        "Saya menguji **6 pendekatan AI berbeda** pada **350.000 data masa depan (7 hari berikutnya)** yang belum pernah dilihat model saat belajar."
    )

    comp = data["model_comp"].copy().sort_values("latent_wape_pct")
    best = comp.iloc[0]
    naive = comp[comp["model"].str.contains("Naive")].iloc[0]
    err_reduction = (naive["latent_wape_pct"] - best["latent_wape_pct"]) / naive["latent_wape_pct"] * 100.0

    st.markdown(
        f"""
        <div class="conclusion-box">
        <b>🏆 Inti Hasil Pengujian:</b><br>
        • <b>Model Terbaik:</b> <b>{best['model']}</b> (gabungan LightGBM 72,5% + PyTorch Deep Learning 22,5% + XGBoost 5,0%).<br>
        • <b>Kesalahan Prediksi Turun Drastis:</b> Dari <b>{naive['latent_wape_pct']:.2f}%</b> (cara lama/Naive) turun menjadi <b>{best['latent_wape_pct']:.2f}%</b> (<b>{err_reduction:.1f}% lebih akurat</b>!).<br>
        • <b>Membaca Kenyataan Lebih Baik (R²):</b> Naik dari <b>{naive['latent_r2']*100:.1f}% → {best['latent_r2']*100:.1f}%</b>.<br>
        • <b>Bebas Jebakan Pelit Stok:</b> Cara lama menebak <b>{abs(naive['latent_bias_pct']):.1f}% terlalu rendah</b> karena tertipu rak kosong, sedangkan StockLens memangkas bias tersebut lebih dari separuhnya.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_m = px.bar(
            comp, x="latent_wape_pct", y="model", orientation="h",
            color="latent_wape_pct", color_continuous_scale="Tealgrn",
            title="Tingkat Kesalahan Prediksi — Makin Kecil Makin Akurat (WAPE %)",
            labels={"latent_wape_pct": "Kesalahan Prediksi (%)", "model": ""}, height=380,
        )
        fig_m.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_m, use_container_width=True)

    with col2:
        fi = data["feature_imp"].head(10).copy()
        fi["Faktor Bisnis"] = fi["feature"].map(lambda x: FEATURE_LABELS_ID.get(x, x))
        fi = fi.iloc[::-1]
        fig_fi = px.bar(
            fi, x="importance_gain_pct", y="Faktor Bisnis", orientation="h",
            title="Faktor Apa yang Paling Menentukan Permintaan Produk Segar?",
            labels={"importance_gain_pct": "Pengaruh (%)", "Faktor Bisnis": ""},
            color_discrete_sequence=["#1B4F72"], height=380,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("📈 Uji Coba Prediksi 7 Hari ke Depan vs Kenyataan per Kota")
    fc = data["city_fc"]
    selected_city = st.selectbox("Pilih Kota untuk Melihat Akurasi Prediksi 7 Hari:", sorted(fc["city_id"].unique()), format_func=lambda c: f"Kota {int(c)}")
    sub_fc = fc[fc["city_id"] == selected_city].sort_values("dt")

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["recovered_demand"], mode="lines+markers", name="Permintaan Asli (Target)", line=dict(color="#1C2833", width=3)))
    fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["pred_hybrid"], mode="lines+markers", name="Prediksi AI StockLens (Terbaik)", line=dict(color="#16A085", width=2.5)))
    fig_fc.add_trace(go.Scatter(x=sub_fc["dt"], y=sub_fc["pred_naive"], mode="lines+markers", name="Prediksi Cara Lama (Sering Kurang)", line=dict(color="#C0392B", width=2, dash="dash")))
    fig_fc.update_layout(height=390, yaxis_title="Total Permintaan Harian (Unit)", hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>💡 Cara Membaca Grafik di Atas:</b> Garis hitam adalah permintaan asli pembeli.
        Lihat bagaimana <b>garis merah putus-putus (Cara Lama) selalu jauh di bawah garis hitam</b> (akibatnya toko kehabisan stok!),
        sedangkan <b>garis hijau (AI StockLens) mengikuti garis hitam jauh lebih rapat</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📚 Lihat Tabel Lengkap Metrik Teknis & Glosarium (Untuk Laporan / Dosen)"):
        st.dataframe(
            comp[["model", "training_target", "latent_wape_pct", "latent_rmse", "latent_mae", "latent_r2", "latent_bias_pct", "instock_wape_pct", "runtime_sec"]],
            use_container_width=True, hide_index=True,
        )
        st.markdown(
            """
            - **WAPE (Weighted Absolute Percentage Error):** Total kesalahan prediksi dibagi total permintaan asli. Standar emas di industri ritel.
            - **RMSE & MAE:** Rata-rata selisih prediksi vs kenyataan dalam satuan unit produk.
            - **R²:** Persentase variasi permintaan yang berhasil dijelaskan oleh model (mendekati 1,0 = makin bagus).
            - **In-Stock WAPE:** Akurasi diuji khusus pada hari ketika rak **tidak pernah kosong** (bukti objektif bahwa StockLens tetap lebih akurat bahkan pada data tanpa *stockout*).
            """
        )


def render_page_conclusions_real_world(data: dict) -> None:
    st.title("💰 Kesimpulan Akhir & Kelayakan Penerapan di Dunia Nyata")
    st.markdown(
        "Halaman ini menjawab pertanyaan paling penting: **Apakah program ini benar-benar berguna, hemat uang, dan bisa dipakai di supermarket sungguhan?**"
    )

    # Live ROI Simulator
    st.subheader("🧮 Kalkulator Dampak Finansial Supermarket (Ubah Sesuai Harga Produk)")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        unit_margin = st.slider("Rata-rata Untung Bersih per Produk Segar (Rp)", 2000, 20000, int(AVG_UNIT_MARGIN_IDR), step=500)
    with c_s2:
        unit_waste = st.slider("Rata-rata Kerugian jika 1 Produk Busuk / Tidak Terjual (Rp)", 3000, 30000, int(AVG_UNIT_WASTE_COST_IDR), step=500)

    biz = data["business_impact"].copy()
    biz["Biaya Barang Busuk (Juta Rp)"] = (biz["overstock_units"] * unit_waste / 1e6).round(2)
    biz["Untung Hilang karena Kosong (Juta Rp)"] = (biz["understock_units"] * unit_margin / 1e6).round(2)
    biz["Total Kerugian Inventori (Juta Rp)"] = (biz["Biaya Barang Busuk (Juta Rp)"] + biz["Untung Hilang karena Kosong (Juta Rp)"]).round(2)
    biz = biz.sort_values("Total Kerugian Inventori (Juta Rp)")

    best_biz = biz.iloc[0]
    naive_biz = biz[biz["model"].str.contains("Naive")].iloc[0]
    weekly_saving = naive_biz["Total Kerugian Inventori (Juta Rp)"] - best_biz["Total Kerugian Inventori (Juta Rp)"]
    annual_saving_b = (weekly_saving * 52.0) / 1000.0

    k1, k2, k3 = st.columns(3)
    k1.metric("Penghematan per Minggu", f"Rp {weekly_saving:,.1f} Juta", f"Model: {best_biz['model']}")
    k2.metric("Estimasi Penghematan per Tahun", f"Rp {annual_saving_b:,.2f} Miliar", "Skala 898 Toko / 18 Kota")
    k3.metric("Kenaikan Ketersediaan Rak", f"{best_biz['fill_rate_pct']:.1f}%", f"+{best_biz['fill_rate_pct'] - naive_biz['fill_rate_pct']:.1f}% vs Cara Lama")

    fig_b = go.Figure()
    fig_b.add_trace(go.Bar(y=biz["model"], x=biz["Biaya Barang Busuk (Juta Rp)"], name="Biaya Barang Busuk (Overstock)", orientation="h", marker_color="#E67E22"))
    fig_b.add_trace(go.Bar(y=biz["model"], x=biz["Untung Hilang karena Kosong (Juta Rp)"], name="Untung Hilang (Rak Kosong)", orientation="h", marker_color="#C0392B"))
    fig_b.update_layout(barmode="stack", height=390, xaxis_title="Total Kerugian 7 Hari (Juta Rp) — Makin Pendek Makin Hemat", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_b, use_container_width=True)

    st.markdown("---")
    st.subheader("📌 Jawaban Tegas: Berguna & Bisa Diterapkan di Dunia Nyata?")

    q1, q2 = st.columns(2)
    with q1:
        st.markdown(
            f"""
            <div class="conclusion-box">
            <b>1. Apakah program ini menyelesaikan masalah?</b><br>
            <b>YA.</b> Masalah utama supermarket produk segar (salah pesan stok karena tertipu rak kosong) berhasil diselesaikan secara terukur:
            kesalahan prediksi turun <b>17,8%</b>, ketersediaan rak naik <b>+{best_biz['fill_rate_pct'] - naive_biz['fill_rate_pct']:.1f}%</b>, dan biaya kerugian toko turun <b>Rp {weekly_saving:,.1f} Juta/minggu</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="insight-box">
            <b>3. Cara Penerapan di Supermarket Sungguhan (Super Indo / Ranch Market / Alfamidi):</b><br>
            • <b>Malam hari (22:00):</b> Data transaksi kasir (POS) & stok akhir seluruh cabang masuk otomatis ke cluster <b>Apache Spark</b>.<br>
            • <b>Tengah malam (00:00):</b> Sistem menarik prakiraan cuaca besok (API BMKG) & jadwal promo marketing, lalu AI menghitung angka pesanan per toko-produk.<br>
            • <b>Pagi hari (05:00):</b> Daftar rekomendasi stok otomatis dikirim ke gudang pusat (ERP) untuk pengiriman buah/sayur segar hari itu.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with q2:
        st.markdown(
            """
            <div class="conclusion-box">
            <b>2. Apakah berguna di dunia nyata?</b><br>
            <b>SANGAT BERGUNA.</b> Di dunia nyata, margin supermarket produk segar tipis sementara risiko busuk sangat tinggi.
            Mengurangi <i>stockout</i> sekaligus menahan <i>food waste</i> berdampak langsung pada profitabilitas perusahaan dan mengurangi limbah makanan (<i>sustainability</i>).
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="warning-box">
            <b>4. Batasan Saat Ini & Pengembangan Lanjutan (Transparansi Akademis):</b><br>
            • Dataset saat ini belum menyertakan <i>waktu kirim pemasok (lead time)</i> dan <i>umur simpan spesifik</i> tiap produk (misal ikan 1 hari vs apel 7 hari).<br>
            • Untuk produksi penuh di industri, rekomendasi AI dapat ditambah aturan <i>safety stock</i> berdasarkan umur simpan dan kapasitas kulkas/rak masing-masing cabang.
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    try:
        data = load_dashboard_data()
    except FileNotFoundError as exc:
        st.error(f"File hasil pipeline tidak ditemukan ({exc}). Jalankan `python scripts/run_all.py` terlebih dahulu.")
        st.stop()

    st.sidebar.title("🥬 StockLens-Spark")
    st.sidebar.caption("Asisten AI Pengatur Stok Produk Segar Supermarket")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "🧭 Pilih Halaman (Ikuti Urutan 1 → 5):",
        [
            "1. 🏠 Mulai di Sini (Ringkasan)",
            "2. 🛒 Rekomendasi Stok Besok",
            "3. 🔍 Bedah Masalah Toko",
            "4. 🤖 Pembuktian Akurasi AI",
            "5. 💰 Kesimpulan & Dunia Nyata",
        ],
    )

    st.sidebar.markdown("---")
    audit = data["audit"]
    st.sidebar.markdown("**Ringkasan Data:**")
    st.sidebar.caption(
        f"• {audit['total_rows']:,} transaksi asli\n"
        f"• {audit['n_cities']} kota & {audit['n_stores']} cabang\n"
        f"• {audit['n_products']} produk segar\n"
        f"• Mesin Big Data: Apache Spark 3.5"
    )

    if page.startswith("1."):
        render_page_overview(data)
    elif page.startswith("2."):
        render_page_restock_simulator(data)
    elif page.startswith("3."):
        render_page_problem_diagnosis(data)
    elif page.startswith("4."):
        render_page_ai_proof(data)
    else:
        render_page_conclusions_real_world(data)


if __name__ == "__main__":
    main()
