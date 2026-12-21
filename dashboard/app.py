"""StockLens-Spark: Dashboard Prediksi Permintaan Produk Supermarket Multi-Wilayah.

Dirancang 100% ramah orang awam dengan NAMA PRODUK & NAMA KOTA NYATA (33 kategori produk
supermarket di 22 kota nyata, 3 juta+ data transaksi diolah dengan Apache Spark + Hybrid AI).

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
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import AVG_UNIT_MARGIN_IDR, AVG_UNIT_OVERSTOCK_COST_IDR, METRICS_DIR, SPARK_ANALYTICS_DIR

st.set_page_config(
    page_title="StockLens-Spark | Prediksi Permintaan Produk Supermarket",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    "roll_mean_14d_sales": "Rata-rata Penjualan 2 Minggu Terakhir",
    "roll_mean_28d_sales": "Rata-rata Penjualan 1 Bulan Terakhir",
    "roll_mean_56d_sales": "Rata-rata Penjualan 2 Bulan Terakhir",
    "same_dow_4w_avg": "Rata-rata Hari yang Sama (4 Minggu Terakhir)",
    "store_family_avg_sales": "Karakteristik Produk di Cabang Tersebut",
    "family_avg_sales": "Tingkat Popularitas Kategori Produk",
    "lag_16_sales": "Penjualan 16 Hari Sebelumnya",
    "lag_21_sales": "Penjualan 3 Minggu Sebelumnya",
    "lag_28_sales": "Penjualan 4 Minggu Sebelumnya",
    "onpromotion": "Jumlah Item Produk Sedang Promo",
    "log_onpromotion": "Intensitas Promo Produk",
    "roll_mean_7d_promo": "Rata-rata Promo 7 Hari Terakhir",
    "day_of_week": "Hari dalam Seminggu (Senin–Minggu)",
    "is_weekend": "Status Akhir Pekan (Sabtu/Minggu)",
    "is_payday": "Status Tanggal Gajian (Tgl 1 / 15 / 30)",
    "is_any_holiday": "Hari Libur Nasional / Daerah",
    "oil_price": "Harga Minyak Dunia (Indikator Ekonomi)",
    "roll_mean_28d_transactions": "Ramainya Pengunjung Cabang Toko",
    "sales_momentum_14v56": "Tren Kenaikan / Penurunan Permintaan",
    "roll_max_28d_sales": "Puncak Penjualan 1 Bulan Terakhir",
    "roll_std_28d_sales": "Tingkat Naik-Turun Penjualan",
    "store_nbr": "Identitas Cabang Toko",
    "family_id": "Kategori Produk Supermarket",
    "city_id": "Wilayah Kota",
}


def _analytics_path(filename: str) -> Path:
    p1 = SPARK_ANALYTICS_DIR / filename
    if p1.exists():
        return p1
    return METRICS_DIR / "analytics" / filename


@st.cache_data
def load_data() -> dict:
    with open(METRICS_DIR / "dataset_audit.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    return {
        "audit": audit,
        "city_sum": pd.read_csv(_analytics_path("city_summary.csv")),
        "prod_sum": pd.read_csv(_analytics_path("product_summary.csv")),
        "monthly": pd.read_csv(_analytics_path("monthly_trend.csv")),
        "dow": pd.read_csv(_analytics_path("dow_pattern.csv")),
        "cal": pd.read_csv(_analytics_path("calendar_impact.csv")),
        "comp": pd.read_csv(METRICS_DIR / "model_comparison.csv"),
        "biz": pd.read_csv(METRICS_DIR / "business_impact.csv"),
        "fi": pd.read_csv(METRICS_DIR / "feature_importance.csv"),
        "val_prod": pd.read_csv(METRICS_DIR / "val_product_daily_forecasts.csv", parse_dates=["dt"]),
        "fut_prod_sum": pd.read_csv(METRICS_DIR / "future_product_summary.csv"),
        "fut_prod_daily": pd.read_csv(METRICS_DIR / "future_product_daily.csv", parse_dates=["dt"]),
        "fut_city_prod": pd.read_csv(METRICS_DIR / "future_city_product_summary.csv"),
    }


def render_page_1_direct_answer(data: dict) -> None:
    audit = data["audit"]
    comp = data["comp"].sort_values("wape_pct")
    best = comp.iloc[0]
    naive = comp[comp["model"].str.contains("Cara Lama")].iloc[0]
    biz = data["biz"].sort_values("total_mismatch_cost_billion_idr")
    best_biz = biz.iloc[0]
    naive_biz = biz[biz["model"].str.contains("Cara Lama")].iloc[0]
    saving_16d = naive_biz["total_mismatch_cost_billion_idr"] - best_biz["total_mismatch_cost_billion_idr"]

    st.title("🛒 StockLens-Spark: Prediksi Permintaan Produk Supermarket Masa Depan")
    st.markdown(
        "#### *Menjawab pertanyaan paling penting di supermarket modern: **Produk apa saja yang paling dicari 16 hari ke depan, di kota mana, dan berapa stok yang harus disiapkan?***"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Transaksi Diolah (Spark)", f"{audit['total_rows'] / 1e6:.2f} Juta Baris", f"{audit['n_cities']} Kota · {audit['n_stores']} Cabang")
    c2.metric("Produk Nyata Diprediksi", f"{audit['n_products']} Kategori", "Sembako, Sayur, Susu, Roti, dll.")
    c3.metric("Akurasi AI (Kemiripan R²)", f"{best['r2'] * 100:.1f}%", f"Error turun {naive['wape_pct'] - best['wape_pct']:.1f}% vs Cara Lama")
    c4.metric("Penghematan Biaya Stok", f"Rp {saving_16d:,.2f} Miliar", "Per 16 hari (54 cabang)")

    st.markdown("---")
    st.subheader("🔥 Jawaban Langsung: Top 12 Produk Paling Dicari 16 Hari ke Depan (16–31 Agustus 2017)")

    fut = data["fut_prod_sum"].head(12).copy()
    fut["Nama Produk"] = fut["product_name_id"] + " (" + fut["family"] + ")"

    fig = px.bar(
        fut.iloc[::-1],
        x="future_16d_forecast",
        y="Nama Produk",
        orientation="h",
        color="rekomendasi_stok",
        color_discrete_map={
            "🔥 Tambah Stok (Permintaan Naik)": "#E67E22",
            "🟢 Pertahankan Stok (Stabil)": "#16A085",
            "🟡 Kurangi Pesanan (Permintaan Turun)": "#7F8C8D",
        },
        text=fut.iloc[::-1].apply(lambda r: f"{r['future_16d_forecast']/1e3:,.0f} ribu unit ({r['change_vs_prev_16d_pct']:+.1f}%)", axis=1),
        labels={"future_16d_forecast": "Perkiraan Permintaan 16 Hari ke Depan (Unit)", "Nama Produk": "", "rekomendasi_stok": "Aksi Stok"},
        height=520,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_range=[0, fut["future_16d_forecast"].max() * 1.28], legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)

    top3 = fut.head(3)["product_name_id"].tolist()
    naik_cnt = int((data["fut_prod_sum"]["rekomendasi_stok"].str.contains("Tambah")).sum())
    turun_cnt = int((data["fut_prod_sum"]["rekomendasi_stok"].str.contains("Kurangi")).sum())

    st.markdown(
        f"""
        <div class="conclusion-box">
        <b>💡 Ringkasan Eksekutif untuk Orang Awam & Manajer Supermarket:</b><br>
        • <b>3 Produk dengan Permintaan Terbesar 16 Hari ke Depan:</b> <b>{top3[0]}</b>, <b>{top3[1]}</b>, dan <b>{top3[2]}</b>.<br>
        • <b>Aksi Stok Otomatis:</b> Dari 33 kategori produk, AI merekomendasikan <b>tambah stok pada {naik_cnt} kategori</b> yang permintaannya naik dan <b>kurangi pesanan pada {turun_cnt} kategori</b> agar tidak menumpuk di gudang.<br>
        • <b>Ingin cek rincian per produk & per kota?</b> Buka menu <b>2. Cek Prediksi Produk & Kota</b> di sebelah kiri!
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🧭 Bagaimana Program Ini Bekerja? (4 Langkah Sederhana)")
    s1, s2, s3, s4 = st.columns(4)
    s1.info("**1. Kumpulkan 6 Tabel Data**\n\n3 juta baris transaksi kasir, daftar 54 cabang (22 kota), promo, hari libur, harga minyak, & jumlah pengunjung.")
    s2.info("**2. Olah dengan Apache Spark**\n\nMenggabungkan jutaan baris secara cepat & membuat pola riwayat belanja 2–8 minggu tanpa bocor data masa depan.")
    s3.info("**3. Prediksi Hybrid AI**\n\nMenggabungkan 3 AI terbaik (LightGBM + PyTorch Deep Learning + XGBoost) untuk menebak permintaan 16 hari ke depan.")
    s4.success("**4. Daftar Pesanan Stok**\n\nMenghasilkan angka pesanan konkret per kategori produk & per kota, sehingga toko hemat miliaran Rupiah.")


def render_page_2_product_city_explorer(data: dict) -> None:
    st.title("📦 Cek Prediksi Masa Depan per Produk & Kota")
    st.markdown(
        "Pilih **kategori produk nyata** dan **wilayah kota nyata** di bawah ini untuk melihat berapa permintaan yang diprediksi AI selama **16 hari ke depan (`16–31 Agustus 2017`)**."
    )

    fut_sum = data["fut_prod_sum"]
    fut_daily = data["fut_prod_daily"]
    val_prod = data["val_prod"]
    fut_cp = data["fut_city_prod"]

    # Bagian 1: Proyeksi 16 Hari ke Depan per Kategori Produk
    st.subheader("1. Grafik Proyeksi 16 Hari ke Depan untuk Produk Tertentu (Skala Nasional — 54 Toko)")
    prod_list = fut_sum["family"].tolist()
    label_map = {r["family"]: f"{r['product_name_id']} ({r['family']})" for _, r in fut_sum.iterrows()}

    sel_fam = st.selectbox("Pilih Kategori Produk Supermarket:", prod_list, format_func=lambda x: label_map[x])
    row_p = fut_sum[fut_sum["family"] == sel_fam].iloc[0]
    v_sub = val_prod[val_prod["family"] == sel_fam].sort_values("dt")
    f_sub = fut_daily[fut_daily["family"] == sel_fam].sort_values("dt")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Perkiraan Total 16 Hari ke Depan", f"{row_p['future_16d_forecast']:,.0f} unit")
    k2.metric("Rata-rata Pesanan per Hari", f"{row_p['avg_daily_forecast']:,.0f} unit/hari")
    k3.metric("Dibanding 16 Hari Sebelumnya", f"{row_p['change_vs_prev_16d_pct']:+.1f}%", f"Sebelumnya: {row_p['prev_16d_actual']:,.0f} unit")
    k4.metric("Rekomendasi Aksi AI", row_p["rekomendasi_stok"].split("(")[0].strip(), row_p["rekomendasi_stok"].split("(")[-1].replace(")", ""))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v_sub["dt"], y=v_sub["actual_sales"], mode="lines+markers", name="Penjualan Aktual (16 Hari Terakhir)", line=dict(color="#1C2833", width=2.4)))
    fig.add_trace(go.Scatter(x=f_sub["dt"], y=f_sub["forecast_units"], mode="lines+markers", name="Prediksi Masa Depan (AI StockLens)", line=dict(color="#16A085", width=3)))
    fig.add_vline(x=f_sub["dt"].min().timestamp() * 1000, line_dash="dot", line_color="#E67E22", annotation_text="Batas Hari Ini → Masa Depan")
    fig.update_layout(height=410, yaxis_title="Permintaan Harian (Unit)", hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander(f"📋 Lihat Jadwal Pesanan Harian (16–31 Agustus 2017) untuk {label_map[sel_fam]}"):
        tbl = f_sub[["dt", "forecast_units", "promo_items", "is_holiday", "is_payday"]].copy()
        tbl["dt"] = tbl["dt"].dt.strftime("%Y-%m-%d (%A)")
        tbl["is_holiday"] = tbl["is_holiday"].map({1: "Ya (Libur)", 0: "Tidak"})
        tbl["is_payday"] = tbl["is_payday"].map({1: "Ya (Gajian)", 0: "Tidak"})
        st.dataframe(
            tbl.rename(columns={
                "dt": "Tanggal Masa Depan",
                "forecast_units": "Rekomendasi Stok AI (Unit)",
                "promo_items": "Jumlah Item Promo",
                "is_holiday": "Hari Libur?",
                "is_payday": "Tanggal Gajian?",
            }),
            use_container_width=True,
            hide_index=True,
        )

    # Bagian 2: Cek Permintaan di Kota Spesifik
    st.markdown("---")
    st.subheader("2. Daftar Kebutuhan Stok 16 Hari ke Depan per Wilayah Kota Nyata")
    cities = sorted(fut_cp["city"].unique().tolist())
    default_idx = cities.index("Quito") if "Quito" in cities else 0
    sel_city = st.selectbox("Pilih Kota Tujuan Distribusi:", cities, index=default_idx)

    c_sub = fut_cp[fut_cp["city"] == sel_city].sort_values("future_16d_forecast", ascending=False)
    n_st = int(c_sub["n_stores"].max())
    st_name = c_sub["state"].iloc[0]

    st.caption(f"Wilayah: **Kota {sel_city} (Provinsi {st_name})** · Jumlah Cabang Supermarket: **{n_st} toko**")

    c_top10 = c_sub.head(10).copy()
    c_top10["Produk"] = c_top10["product_name_id"] + " (" + c_top10["family"] + ")"
    fig_c = px.bar(
        c_top10.iloc[::-1], x="future_16d_forecast", y="Produk", orientation="h",
        color="change_pct", color_continuous_scale="Tealgrn",
        labels={"future_16d_forecast": "Perkiraan Permintaan 16 Hari (Unit)", "Produk": "", "change_pct": "Perubahan (%)"},
        title=f"Top 10 Produk Paling Dicari di Kota {sel_city} (16–31 Agustus 2017)",
        height=400,
    )
    st.plotly_chart(fig_c, use_container_width=True)

    st.dataframe(
        c_sub[["product_name_id", "family", "prev_16d_actual", "future_16d_forecast", "change_pct", "promo_items"]].rename(columns={
            "product_name_id": "Nama Produk (Indonesia)",
            "family": "Kategori Asli",
            "prev_16d_actual": "Aktual 16 Hari Lalu (Unit)",
            "future_16d_forecast": "Prediksi 16 Hari Depan (Unit)",
            "change_pct": "Perubahan (%)",
            "promo_items": "Total Item Promo",
        }),
        use_container_width=True,
        hide_index=True,
    )


def render_page_3_patterns(data: dict) -> None:
    st.title("🏙️ Mengapa Permintaan Naik-Turun? (Analisis Wilayah, Akhir Pekan, & Gajian)")
    st.markdown(
        "Hasil query **Apache Spark SQL** pada seluruh **3 juta baris transaksi historis (2013–2017)**. "
        "Pola inilah yang dipelajari AI untuk membuat prediksi masa depan."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Wilayah Kota dengan Permintaan Terbesar")
        city = data["city_sum"].head(12).iloc[::-1]
        fig_c = px.bar(
            city, x="total_sales_units", y="city", orientation="h",
            color="n_stores", color_continuous_scale="Blues",
            labels={"total_sales_units": "Total Penjualan Historis (Unit)", "city": "Kota", "n_stores": "Jumlah Toko"},
            height=410,
        )
        st.plotly_chart(fig_c, use_container_width=True)
        top_city = data["city_sum"].iloc[0]
        st.markdown(
            f"""
            <div class="insight-box">
            <b>💡 Kesimpulan Wilayah:</b> <b>Kota {top_city['city']}</b> ({int(top_city['n_stores'])} cabang) adalah pusat permintaan terbesar.
            Gudang distribusi utama harus memprioritaskan stok cadangan untuk kota-kota besar ini terutama menjelang akhir pekan.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("2. Hari Apa Supermarket Paling Ramai?")
        dow = data["dow"]
        fig_d = px.bar(
            dow, x="day_name", y="avg_daily_total_units",
            color=dow["day_name"].isin(["Sabtu", "Minggu"]).map({True: "Akhir Pekan", False: "Hari Kerja"}),
            color_discrete_map={"Akhir Pekan": "#E67E22", "Hari Kerja": "#16A085"},
            labels={"day_name": "Hari", "avg_daily_total_units": "Rata-rata Permintaan Harian (Unit)", "color": "Jenis Hari"},
            height=410,
        )
        st.plotly_chart(fig_d, use_container_width=True)
        st.markdown(
            """
            <div class="insight-box">
            <b>💡 Kesimpulan Hari Belanja:</b> Permintaan melonjak tajam di hari <b>Sabtu & Minggu</b>.
            Manajer toko wajib memastikan pengiriman stok tambahan tiba paling lambat <b>Jumat malam / Sabtu pagi</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("3. Efek Hari Libur Nasional & Tanggal Gajian (Payday)")
    cal = data["cal"]
    fig_cal = px.bar(
        cal, x="day_category", y="avg_sales_per_sku", color="day_category",
        labels={"day_category": "Jenis Hari", "avg_sales_per_sku": "Rata-rata Penjualan per Produk/Toko"},
        height=350,
    )
    fig_cal.update_layout(showlegend=False)
    st.plotly_chart(fig_cal, use_container_width=True)

    st.markdown(
        """
        <div class="conclusion-box">
        <b>✅ Aksi Operasional:</b> Pada <b>Hari Libur Nasional</b> dan <b>Tanggal Gajian (tanggal 1, 15, 30)</b>, rata-rata belanja masyarakat naik signifikan dibanding hari kerja biasa.
        Karena itu, sistem AI memasukkan kalender libur dan tanggal gajian sebagai faktor wajib dalam memprediksi stok.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_4_ai_proof(data: dict) -> None:
    st.title("🤖 Pembuktian Akurasi AI: Mengapa Model Ini Lebih Pintar dari Cara Lama?")
    st.markdown(
        "Saya menguji **6 metode berbeda** pada **28.512 data ujian 16 hari (`31 Jul – 15 Agt 2017`)** yang sengaja disembunyikan saat model belajar."
    )

    comp = data["comp"].sort_values("wape_pct")
    best = comp.iloc[0]
    naive = comp[comp["model"].str.contains("Cara Lama")].iloc[0]
    err_drop = (naive["wape_pct"] - best["wape_pct"]) / naive["wape_pct"] * 100.0

    st.markdown(
        f"""
        <div class="conclusion-box">
        <b>🏆 Hasil Uji Akurasi:</b><br>
        • <b>Model Terbaik:</b> <b>{best['model']}</b> (gabungan Machine Learning LightGBM + XGBoost + Deep Learning PyTorch).<br>
        • <b>Kesalahan Prediksi Turun Drastis:</b> Dari <b>{naive['wape_pct']:.2f}%</b> (cara lama / rata-rata 28 hari) menjadi hanya <b>{best['wape_pct']:.2f}%</b> (<b>{err_drop:.1f}% lebih akurat</b>!).<br>
        • <b>Tingkat Kemiripan dengan Kenyataan (R²):</b> Mencapai <b>{best['r2']*100:.2f}%</b> (cara lama hanya {naive['r2']*100:.2f}%).
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_m = px.bar(
            comp, x="wape_pct", y="model", orientation="h", color="wape_pct", color_continuous_scale="Tealgrn",
            title="Kesalahan Prediksi / WAPE % (Makin Kecil Makin Akurat)",
            labels={"wape_pct": "Error Prediksi (%)", "model": ""}, height=380,
        )
        fig_m.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_m, use_container_width=True)

    with col2:
        fi = data["fi"].head(10).copy()
        fi["Faktor Bisnis"] = fi["feature"].map(lambda x: FEATURE_LABELS_ID.get(x, x))
        fi = fi.iloc[::-1]
        fig_fi = px.bar(
            fi, x="importance_gain_pct", y="Faktor Bisnis", orientation="h",
            title="10 Faktor Paling Memengaruhi Permintaan Produk",
            labels={"importance_gain_pct": "Pengaruh (%)", "Faktor Bisnis": ""},
            color_discrete_sequence=["#1B4F72"], height=380,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("📈 Bukti Visual: Tebakan AI vs Penjualan Asli (Uji 16 Hari pada Produk Nyata)")
    val_p = data["val_prod"]
    fams = ["GROCERY I", "BEVERAGES", "PRODUCE", "DAIRY", "BREAD/BAKERY", "POULTRY", "MEATS", "CLEANING"]
    avail = [f for f in fams if f in val_p["family"].unique()]
    sel_v = st.selectbox("Pilih Produk untuk Cek Bukti Akurasi:", avail, format_func=lambda f: f"{val_p[val_p['family']==f]['product_name_id'].iloc[0]} ({f})")
    sub_v = val_p[val_p["family"] == sel_v].sort_values("dt")

    fig_v = go.Figure()
    fig_v.add_trace(go.Scatter(x=sub_v["dt"], y=sub_v["actual_sales"], mode="lines+markers", name="Penjualan Aktual", line=dict(color="#1C2833", width=3)))
    fig_v.add_trace(go.Scatter(x=sub_v["dt"], y=sub_v["pred_hybrid"], mode="lines+markers", name="Prediksi AI StockLens", line=dict(color="#16A085", width=2.5)))
    fig_v.add_trace(go.Scatter(x=sub_v["dt"], y=sub_v["pred_naive"], mode="lines+markers", name="Cara Lama (Rata-rata 28 Hari)", line=dict(color="#C0392B", width=2, dash="dash")))
    fig_v.update_layout(height=380, yaxis_title="Penjualan Harian (Unit)", hovermode="x unified", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_v, use_container_width=True)

    st.markdown(
        """
        <div class="insight-box">
        <b>💡 Cara Membaca Grafik:</b> Garis merah putus-putus (<b>Cara Lama</b>) hanya lurus datar sehingga selalu salah besar saat akhir pekan atau tanggal gajian.
        Sebaliknya, garis hijau (<b>AI StockLens</b>) mampu mengikuti naik-turunnya garis hitam (penjualan asli) dengan sangat rapat!
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📚 Tabel Metrik Teknis Lengkap & Glosarium (Untuk Laporan / Dosen)"):
        st.dataframe(comp, use_container_width=True, hide_index=True)
        st.markdown(
            "- **WAPE (%):** Persentase kesalahan total prediksi dibanding total penjualan asli.\n"
            "- **RMSLE:** Metrik standar kompetisi ritel untuk mengukur akurasi lintas produk bervolume kecil hingga besar.\n"
            "- **R²:** Persentase variasi pola belanja yang berhasil dijelaskan oleh model AI (makin dekat 1,00 makin baik)."
        )


def render_page_5_roi_conclusion(data: dict) -> None:
    st.title("💰 Penghematan Rupiah & Kesimpulan Dunia Nyata")
    st.markdown("Hitung sendiri berapa besar penghematan biaya supermarket saat beralih dari cara lama ke **StockLens-Spark**.")

    c1, c2 = st.columns(2)
    with c1:
        unit_margin = st.slider("Untung Bersih per Unit Terjual (Rp)", 2000, 15000, int(AVG_UNIT_MARGIN_IDR), step=500)
    with c2:
        unit_overstock = st.slider("Biaya Kelebihan Stok / Penyusutan per Unit (Rp)", 3000, 20000, int(AVG_UNIT_OVERSTOCK_COST_IDR), step=500)

    biz = data["biz"].copy()
    biz["Biaya Overstock (Miliar Rp)"] = (biz["overstock_units"] * unit_overstock / 1e9).round(2)
    biz["Untung Hilang / Kosong (Miliar Rp)"] = (biz["understock_units"] * unit_margin / 1e9).round(2)
    biz["Total Kerugian 16 Hari (Miliar Rp)"] = (biz["Biaya Overstock (Miliar Rp)"] + biz["Untung Hilang / Kosong (Miliar Rp)"]).round(2)
    biz = biz.sort_values("Total Kerugian 16 Hari (Miliar Rp)")

    best_b = biz.iloc[0]
    naive_b = biz[biz["model"].str.contains("Cara Lama")].iloc[0]
    save_16d = naive_b["Total Kerugian 16 Hari (Miliar Rp)"] - best_b["Total Kerugian 16 Hari (Miliar Rp)"]
    save_year = save_16d * (365.0 / 16.0)

    k1, k2, k3 = st.columns(3)
    k1.metric("Penghematan per 16 Hari", f"Rp {save_16d:,.2f} Miliar", f"Model: {best_b['model']}")
    k2.metric("Estimasi Penghematan per Tahun", f"Rp {save_year:,.1f} Miliar", "Untuk 54 Cabang di 22 Kota")
    k3.metric("Ketersediaan Barang di Rak", f"{best_b['fill_rate_pct']:.2f}%", f"+{best_b['fill_rate_pct'] - naive_b['fill_rate_pct']:.2f}% vs Cara Lama")

    fig_b = go.Figure()
    fig_b.add_trace(go.Bar(y=biz["model"], x=biz["Biaya Overstock (Miliar Rp)"], name="Biaya Kelebihan Stok (Miliar Rp)", orientation="h", marker_color="#E67E22"))
    fig_b.add_trace(go.Bar(y=biz["model"], x=biz["Untung Hilang / Kosong (Miliar Rp)"], name="Untung Hilang / Rak Kosong (Miliar Rp)", orientation="h", marker_color="#C0392B"))
    fig_b.update_layout(barmode="stack", height=390, xaxis_title="Total Kerugian 16 Hari (Miliar Rp) — Makin Pendek Makin Hemat", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig_b, use_container_width=True)

    st.markdown("---")
    st.subheader("✅ Kesimpulan Akhir Proyek")
    q1, q2 = st.columns(2)
    with q1:
        st.markdown(
            f"""
            <div class="conclusion-box">
            <b>1. Jelas Produk Apa yang Diprediksi & Berguna di Dunia Nyata:</b><br>
            Sistem ini secara nyata memprediksi kebutuhan 16 hari ke depan untuk <b>33 kategori produk supermarket nyata</b>
            (Bahan Pokok, Minuman, Sayur & Buah, Susu, Roti, Daging, dll.) di <b>22 kota nyata</b>,
            dengan penghematan sekitar <b>Rp {save_16d:,.2f} Miliar per 16 hari</b> dibanding cara lama.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with q2:
        st.markdown(
            """
            <div class="insight-box">
            <b>2. Siap Diterapkan di Supermarket Modern:</b><br>
            Karena seluruh proses data berjalan di <b>Apache Spark (Big Data)</b>, pipeline ini bisa langsung disambungkan
            ke mesin kasir (POS), jadwal promo, dan sistem gudang (ERP) jaringan ritel modern untuk mencetak
            <b>rencana pengadaan stok 2 minggu ke depan secara otomatis</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    try:
        data = load_data()
    except FileNotFoundError as exc:
        st.error(f"Data hasil pipeline belum ditemukan ({exc}). Jalankan `python scripts/run_all.py` terlebih dahulu.")
        st.stop()

    st.sidebar.title("🛒 StockLens-Spark")
    st.sidebar.caption("Prediksi Permintaan Produk Supermarket Multi-Kota")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "🧭 Pilih Halaman (Urutan 1 → 5):",
        [
            "1. 🏠 Jawaban Langsung (Top Produk)",
            "2. 📦 Cek Prediksi Produk & Kota",
            "3. 🏙️ Pola Wilayah, Libur & Gajian",
            "4. 🤖 Pembuktian Akurasi AI",
            "5. 💰 Penghematan & Kesimpulan",
        ],
    )

    st.sidebar.markdown("---")
    audit = data["audit"]
    st.sidebar.caption(
        f"**Skala Big Data:**\n"
        f"• {audit['total_rows']:,} baris transaksi\n"
        f"• {audit['n_cities']} kota nyata · {audit['n_stores']} toko\n"
        f"• {audit['n_products']} kategori produk nyata\n"
        f"• Horizon: 16 hari masa depan"
    )

    if page.startswith("1."):
        render_page_1_direct_answer(data)
    elif page.startswith("2."):
        render_page_2_product_city_explorer(data)
    elif page.startswith("3."):
        render_page_3_patterns(data)
    elif page.startswith("4."):
        render_page_4_ai_proof(data)
    else:
        render_page_5_roi_conclusion(data)


if __name__ == "__main__":
    main()
