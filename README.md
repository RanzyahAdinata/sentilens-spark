# StockLens-Spark 🥬⚡

**Stockout-Aware Fresh Retail Demand Forecasting for Multi-Region Modern Supermarkets using Apache Spark & Hybrid Machine Learning–Deep Learning**

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-2E8B57)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Tugas Besar Mata Kuliah: Artificial Intelligence dan Big Data**  
> **Studi Kasus 2:** Prediksi Permintaan Pasar (*Market Demand Forecasting* — Konteks Bisnis: Supermarket & Ritel Modern Multi-Cabang)

---

## 📌 Ringkasan Proyek

Dalam operasional **supermarket dan ritel modern**, pengelolaan produk segar (*perishable goods* seperti buah, sayur, daging, dan seafood) menghadapi dilema ganda:
1. **Overstock → *Food Waste* / Kerugian Barang Busuk:** Masa simpan sangat pendek (1–3 hari).
2. **Understock → *Stockout* & *Censored Demand*:** Pada dataset ini, **44,03% hari penjualan mengalami kehabisan stok (*stockout*)** dengan rata-rata **3,18 jam kosong per hari**. Model AI konvensional yang dilatih langsung pada angka penjualan mentah (`sale_amount`) belajar meniru penjualan yang terpotong (*censored*), sehingga terus-menerus melakukan *under-forecasting* (**bias −30,42%**).

**StockLens-Spark** mengatasi masalah tersebut secara *end-to-end* pada skala **Big Data (4,85 juta baris)** menggunakan **Apache Spark (PySpark)** untuk pemulihan permintaan laten (*Stockout-Aware Latent Demand Recovery*) dan *distributed feature engineering*, lalu membandingkan **6 arsitektur AI** — mulai dari **Spark MLlib (Distributed GBT)**, **LightGBM (Naive vs Stockout-Aware)**, **XGBoost**, **PyTorch Deep Learning (Entity-Embedding ResNet-MLP)**, hingga **StockLens Hybrid Ensemble**.

---

## 🏗️ Arsitektur Sistem

```mermaid
flowchart LR
    A["FreshRetailNet-50K\n(4.85M Rows Parquet)\n18 Cities · 898 Stores · 865 SKUs"] --> B["Apache Spark (PySpark)\nCleaning, Deduplication &\nWinsorization"]
    B --> C["Stockout-Aware\nLatent Demand Recovery\n(Intraday Hourly Weights)"]
    C --> D["Distributed Feature Store\n(58 Features: Lag, Rolling,\nWeather, Promo, Hierarchy)"]
    C --> E["Spark SQL Analytics\n(Multi-City, Intraday,\nWeather & Stockout KPIs)"]
    D --> F1["Spark MLlib\nGBTRegressor (Distributed)"]
    D --> F2["LightGBM & XGBoost\n(log1p Tabular GBDT)"]
    D --> F3["PyTorch DeepNet\n(Entity-Emb ResNet-MLP)"]
    F2 --> G["StockLens Hybrid Ensemble\n(72.5% LGB + 22.5% DL + 5% XGB)"]
    F3 --> G
    G --> H["Supermarket Business Impact\n& Streamlit Dashboard"]
    E --> H
```

---

## 📊 Profil Dataset Big Data (`FreshRetailNet-50K`)

Sumber: [`Dingdong-Inc/FreshRetailNet-50K`](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (format Apache Parquet).

| Metrik Audit (Apache Spark) | Nilai |
| :--- | ---: |
| **Total Baris Transaksi** | **4,850,000** (`4,500,000` train + `350,000` eval) |
| **Jumlah Time-Series (Toko × SKU)** | **50,000** |
| **Cakupan Wilayah & Jaringan** | **18 Kota** · **898 Toko** · **865 Produk Segar** |
| **Rentang Waktu** | `2024-03-28` s/d `2024-07-02` (97 hari: 90 hari train + 7 hari eval) |
| **Tingkat Hari Stockout** | **44.03%** (rata-rata **3.18 jam** kosong pada jendela 06:00–22:00) |
| **Fitur Eksternal** | Diskon, Aktivitas Promo, Hari Libur, Suhu, Kelembapan, Curah Hujan, Angin, & Array Penjualan/Stok 24 Jam |

---

## 🧪 Metode Pemulihan Permintaan Laten (*Stockout-Aware*)

Di dalam pipeline **Apache Spark**, kami menghitung proporsi permintaan per jam ($w_h, h \in \{0..23\}$) dari seluruh hari tanpa *stockout* (puncak belanja supermarket terjadi pukul **09:00**). Pada hari yang mengalami *stockout*, proporsi permintaan yang sempat teramati adalah $S_{\text{obs}} = \sum_{h: \text{in-stock}} w_h$, sehingga permintaan pasar sebenarnya dipulihkan dengan:

$$\hat{y}_{\text{latent}} = \text{clip}\!\left(\frac{y_{\text{obs}}}{\max(S_{\text{obs}}, 0.25)},\; y_{\text{obs}},\; 2.5 \cdot y_{\text{obs}}\right)$$

---

## 🏆 Hasil Evaluasi & Komparasi 6 Model AI (350.000 Baris *Out-of-Sample Eval*)

| Model AI | Target Latih | Latent WAPE (%) ↓ | Latent RMSE ↓ | Latent R² ↑ | Forecast Bias (%) | In-Stock WAPE (%) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **StockLens Hybrid Ensemble (LGB+XGB+DL)** | `recovered_demand` | **33.08%** | **0.8530** | **0.8396** | **−13.13%** | **29.48%** |
| **LightGBM (Stockout-Aware)** | `recovered_demand` | 33.99% | 0.8920 | 0.8246 | −16.33% | 29.74% |
| **Spark MLlib GBT (Distributed)** | `recovered_demand` | 34.32% | 0.8926 | 0.8244 | −3.25% | 33.85% |
| **XGBoost (Stockout-Aware)** | `recovered_demand` | 34.70% | 0.9615 | 0.7963 | −16.42% | 30.59% |
| **PyTorch DeepNet (Entity-Emb ResNet)** | `recovered_demand` | 34.76% | 0.8689 | 0.8336 | **−2.11%** | 34.49% |
| *LightGBM (Naive Raw Sales — Baseline)* | `sale_amount_clean` | *40.23%* | *1.0891* | *0.7386* | *−30.42%* | *32.04%* |

### Temuan Utama:
* **Stockout-Aware mengalahkan Naive secara telak:** *Hybrid Ensemble* menurunkan WAPE sebesar **7,15 poin persentase (pengurangan error relatif 17,8%)**, menurunkan RMSE sebesar **21,7%**, dan meningkatkan $R^2$ dari **0,7386 → 0,8396**.
* **Validasi pada Ground Truth Tanpa Stockout (`In-Stock WAPE`):** Bahkan pada hari ketika rak tidak pernah kosong (`stock_hour6_22_cnt == 0`), **StockLens Hybrid Ensemble (29,48%)** tetap mengalahkan model Naive (**32,04%**) — membuktikan secara ilmiah bahwa pemulihan *censored demand* menghasilkan pemahaman pola permintaan asli yang lebih akurat.
* **Sinergi Deep Learning + Gradient Boosting:** **PyTorch DeepNet** menghasilkan RMSE tunggal terbaik (**0,8689**) dan bias paling seimbang (**−2,11%**), sehingga penggabungan dengan **LightGBM (72,5%) + PyTorch (22,5%) + XGBoost (5,0%)** memberikan performa terbaik di semua metrik.

---

## 💰 Simulasi Dampak Bisnis Supermarket Modern (7 Hari · 898 Toko)

Asumsi unit ekonomi produk segar: *Average Gross Margin* = **Rp 6.500/unit**, *Average Perishable Waste/Spoilage Cost* = **Rp 11.000/unit**.

| Model AI | Biaya Overstock / Waste (Juta Rp) | Margin Hilang / Understock (Juta Rp) | Total Mismatch Cost (Juta Rp) ↓ | Shelf Fill Rate (%) ↑ |
| :--- | ---: | ---: | ---: | ---: |
| **StockLens Hybrid Ensemble** | 567.74 | 777.03 | **1,344.77** | **76.90%** |
| LightGBM (Stockout-Aware) | 502.72 | 846.13 | 1,348.86 | 74.84% |
| XGBoost (Stockout-Aware) | 520.30 | 859.78 | 1,380.08 | 74.44% |
| *LightGBM (Naive Raw Sales)* | *279.09* | *1,188.19* | *1,467.29* | *64.67%* |
| Spark MLlib GBT (Distributed) | 884.28 | 631.70 | 1,515.98 | 81.22% |
| PyTorch DeepNet (ResNet-MLP) | 929.20 | 620.19 | 1,549.38 | 81.56% |

> **Dampak Finansial:** Beralih dari model prediksi *Naive* ke **StockLens Hybrid Ensemble** menghemat **Rp 122,52 Juta per minggu (~Rp 6,37 Miliar per tahun)** sekaligus menaikkan ketersediaan rak (*Shelf Fill Rate*) sebesar **+12,23 poin persentase** (64,67% → 76,90%).

---

## 📈 Cuplikan Visualisasi Utama

<p align="center">
  <img src="reports/figures/01_daily_demand_vs_stockout.png" alt="Daily Demand vs Stockout" width="90%">
</p>
<p align="center">
  <img src="reports/figures/05_model_comparison_benchmark.png" alt="Model Benchmark" width="90%">
</p>
<p align="center">
  <img src="reports/figures/08_supermarket_business_impact.png" alt="Supermarket Business Impact" width="90%">
</p>

Seluruh **8 grafik beresolusi tinggi (200 DPI)** tersimpan di [`reports/figures/`](reports/figures/).

---

## 📁 Struktur Direktori Proyek

```text
stocklens-spark/
├── dashboard/
│   └── app.py                           # Dashboard interaktif Streamlit + Plotly (5 tab)
├── notebooks/
│   └── 01_stocklens_end_to_end_analysis.ipynb  # Notebook analisis & visualisasi lengkap
├── reports/
│   ├── figures/                         # 8 grafik publikasi (200 DPI PNG)
│   └── metrics/                         # Audit JSON, komparasi model CSV/JSON, & Spark SQL analytics
├── scripts/
│   ├── download_data.py                 # Unduh otomatis FreshRetailNet-50K dari Hugging Face
│   └── run_all.py                       # Orchestrator end-to-end seluruh pipeline
├── src/
│   ├── config.py                        # Konfigurasi path, JAVA_HOME, & parameter bisnis
│   ├── etl/
│   │   └── spark_pipeline.py            # Apache Spark ETL, Stockout Recovery, & Feature Store
│   ├── models/
│   │   ├── metrics.py                   # Metrik retail (WAPE, RMSE, Bias) & simulasi ROI
│   │   ├── train_spark_mllib.py         # Model terdistribusi Spark MLlib GBTRegressor
│   │   └── train_ml_dl.py               # LightGBM, XGBoost, PyTorch DeepNet, & Hybrid Ensemble
│   └── visualization/
│       └── generate_charts.py           # Generator 8 grafik EDA, evaluasi AI, & dampak bisnis
├── requirements.txt
└── README.md
```

---

## 🚀 Cara Menjalankan Proyek

### 1. Prasyarat
* **Python 3.10–3.12** (disarankan 3.12)
* **Java 17 (OpenJDK 17)** untuk Apache Spark 3.5:
  * macOS: `brew install openjdk@17 libomp`
  * Ubuntu/Debian: `sudo apt install openjdk-17-jdk`

### 2. Instalasi Environment
```bash
git clone https://github.com/RanzyahAdinata/stocklens-spark.git
cd stocklens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Menjalankan Seluruh Pipeline Big Data + AI (*End-to-End*)
```bash
python scripts/run_all.py
```
Atau jalankan per tahap secara modular:
```bash
# 1. Unduh dataset FreshRetailNet-50K (~110 MB Parquet, 4.85M baris)
python scripts/download_data.py

# 2. Apache Spark ETL, Stockout-Aware Demand Recovery & Feature Engineering
python src/etl/spark_pipeline.py

# 3. Latih model terdistribusi Apache Spark MLlib GBTRegressor
python src/models/train_spark_mllib.py

# 4. Latih LightGBM (Naive & Stockout-Aware), XGBoost, PyTorch DeepNet & Hybrid Ensemble
python src/models/train_ml_dl.py

# 5. Generate 8 grafik analisis & evaluasi ke reports/figures/
python src/visualization/generate_charts.py
```

### 4. Menjalankan Dashboard Interaktif (Streamlit)
> Dashboard dapat langsung dijalankan bahkan sebelum menjalankan ulang Spark ETL karena ringkasan analitik & metrik hasil eksperimen telah disertakan di `reports/metrics/`.
```bash
streamlit run dashboard/app.py
```

---

## 📄 Lisensi & Sitasi Dataset
* Dataset: **FreshRetailNet-50K** oleh Dingdong Maicai (`Dingdong-Inc/FreshRetailNet-50K`, Hugging Face Datasets).
* Dikembangkan untuk Tugas Besar Mata Kuliah *Artificial Intelligence dan Big Data*.
