# StockLens-Spark 🥬⚡

**Asisten AI & Big Data untuk Memprediksi Permintaan Produk Segar di Supermarket Modern Multi-Kota**

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-2E8B57)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard%20Interaktif-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 2:** Prediksi Permintaan Pasar (*Market Demand Forecasting*)  
> **Konteks Bisnis Nyata:** Jaringan Supermarket & Ritel Modern Multi-Cabang (contoh: Super Indo, Ranch Market, Alfamidi, Hypermart)

---

## 🎯 Program Ini Buat Apa Sih? (Penjelasan untuk Orang Awam)

Bayangkan kamu mengelola ratusan cabang supermarket yang menjual **produk segar mudah busuk** (*perishable goods* seperti sayur, buah, daging, dan ikan). Setiap malam, kamu harus memutuskan: **"Besok tiap cabang harus pesan stok berapa?"**

* Kalau **pesan terlalu banyak** → barang busuk dalam 1–3 hari → **rugi uang & jadi limbah makanan (*food waste*)**.
* Kalau **pesan terlalu sedikit** → barang habis di siang hari → **pembeli kecewa & pindah ke toko sebelah (*lost sales*)**.
* **Masalah Tersembunyi (Jebakan Struk Kasir):** Pada data asli yang saya teliti, **44% hari penjualan mengalami kehabisan stok (*stockout*)** rata-rata **3,18 jam per hari**. Misal bayam habis jam 1 siang, padahal banyak ibu rumah tangga belanja jam 5 sore. Sistem prediksi lama yang hanya melihat struk kasir akan **salah mengira bayam tidak laku**, lalu besok memesan lebih sedikit lagi!

**StockLens-Spark** hadir untuk memecahkan masalah itu:
1. Membaca **4,85 juta data transaksi asli** dari **898 toko di 18 kota** menggunakan **Apache Spark** (mesin pengolah Big Data).
2. **Mendeteksi jam rak kosong (*Stockout-Aware*)** sehingga sistem bisa menghitung **berapa permintaan pembeli yang sebenarnya** seandainya barang tidak habis duluan.
3. Menggabungkan **cuaca (hujan/suhu), jadwal promo/diskon, dan hari libur** ke dalam **Hybrid AI** untuk menghasilkan **rekomendasi pesanan stok besok yang jauh lebih akurat dan hemat biaya**.

---

## 🏗️ Cara Kerja Sistem (Dari Data Kasir Menjadi Keputusan Stok)

```mermaid
flowchart LR
    A["1. Data Transaksi Besar\n4,85 Juta Baris\n(18 Kota · 898 Toko · 865 Produk)"] --> B["2. Olah Big Data (Apache Spark)\nBersihkan data & hitung\npermintaan hilang saat rak kosong"]
    B --> C["3. Siapkan 58 Petunjuk AI\nRiwayat 1–28 hari, cuaca,\ndiskon, hari libur, & kota"]
    C --> D["4. Latih 6 Model AI\nSpark MLlib, LightGBM,\nXGBoost, PyTorch DeepNet"]
    D --> E["5. Gabungkan AI Terbaik\nStockLens Hybrid Ensemble\n(72.5% LGB + 22.5% DL + 5% XGB)"]
    E --> F["6. Hasil Nyata Supermarket\nDaftar Pesanan Stok Besok\n& Dashboard Interaktif"]
```

---

## 📊 Dataset Big Data yang Digunakan (`FreshRetailNet-50K`)

Saya menggunakan dataset transaksi dunia nyata [`Dingdong-Inc/FreshRetailNet-50K`](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) dalam format **Apache Parquet** (format penyimpanan standar industri Big Data yang jauh lebih cepat dan hemat memori dibanding CSV biasa).

| Informasi Data | Detail | Artinya bagi Bisnis |
| :--- | :--- | :--- |
| **Total Catatan** | **4.850.000 baris** (`4,5 juta` latih + `350 ribu` uji) | Skala Big Data sungguhan, tidak cukup diolah dengan Excel biasa |
| **Jaringan Toko** | **18 Kota · 898 Cabang · 865 Produk Segar** | Mewakili jaringan supermarket modern lintas wilayah |
| **Periode Waktu** | **97 Hari** (`28 Mar 2024 – 2 Jul 2024`) | 90 hari untuk belajar pola, 7 hari terakhir untuk ujian prediksi masa depan |
| **Masalah Rak Kosong** | **44,03% hari** (rata-rata kosong **3,18 jam/hari**) | Hampir separuh hari operasional kehilangan pembeli karena kehabisan barang |
| **Faktor Pendukung** | Diskon, Promo, Hari Libur, Suhu, Hujan, Kelembapan, & Catatan Stok per Jam (00–23) | Memungkinkan AI paham kenapa pembeli tiba-tiba ramai saat hujan atau promo |

---

## 🧠 Mengapa Memilih Algoritma Ini? (Teknis Dijelaskan Secara Sederhana)

Agar tidak asal memilih satu algoritma, saya membandingkan **6 pendekatan berbeda** pada **350.000 data masa depan (7 hari uji)** yang sama persis:

| Algoritma AI | Penjelasan Sederhana Cara Kerjanya | Alasan Dipilih dalam Proyek Ini |
| :--- | :--- | :--- |
| **1. Apache Spark MLlib (`GBTRegressor`)** | Kumpulan pohon keputusan yang belajar secara **terdistribusi (paralel)** langsung di dalam mesin Big Data Spark. | Membuktikan bahwa pemodelan AI bisa langsung dijalankan di skala Big Data tanpa perlu memindahkan data keluar dari Spark. |
| **2. LightGBM — *Naive* (Cara Lama)** | Algoritma *Gradient Boosting* cepat, **tetapi dilatih hanya memakai angka struk kasir mentah** (mengabaikan rak kosong). | Dipakai sebagai **pembanding (baseline)** untuk membuktikan seberapa buruk hasil prediksi jika toko tidak memperhitungkan kejadian rak kosong. |
| **3. LightGBM — *Stockout-Aware*** | Sama seperti di atas, namun dilatih menggunakan **permintaan asli yang sudah dipulihkan** dari efek rak kosong. | Sangat kuat dan cepat menangkap pola rumit di data tabel besar (kombinasi cuaca + promo + riwayat 7–28 hari). |
| **4. XGBoost — *Stockout-Aware*** | Algoritma *Gradient Boosting* populer dengan pertumbuhan pohon simetris (*depth-wise*) dan regularisasi ketat. | Menjadi pembanding kuat sekaligus menambah keragaman (*diversity*) agar prediksi tidak bergantung pada satu algoritma saja. |
| **5. PyTorch DeepNet (*Entity-Embedding ResNet-MLP*)** | Jaringan saraf tiruan (**Deep Learning**) yang mempelajari "karakteristik tersembunyi" tiap kota & kategori produk melalui *embedding* dan jalur *residual*. | Memenuhi pendekatan Deep Learning; terbukti menghasilkan tebakan paling seimbang (**bias hanya −2,11%**) dan error kuadrat (RMSE) tunggal terbaik! |
| **6. StockLens Hybrid Ensemble *(Terbaik)*** | **Menggabungkan keputusan 3 AI terbaik** (72,5% LightGBM + 22,5% PyTorch DeepNet + 5,0% XGBoost) seperti rapat 3 ahli sebelum memesan stok. | Memadukan ketajaman pohon keputusan (ML) dengan kehalusan jaringan saraf tiruan (DL) → menghasilkan **akurasi tertinggi & biaya kerugian paling rendah**. |

---

## 🏆 Hasil Evaluasi 6 Model AI (Diuji pada 350.000 Data Masa Depan)

> **Cara membaca tabel di bawah untuk orang awam:**
> * **Kesalahan Prediksi / WAPE (%) ↓:** Makin **kecil** makin akurat (0% berarti tebakan sempurna).
> * **Kemiripan Pola / R² ↑:** Makin dekat **100%** (1,00) makin pintar AI meniru pola belanja asli.
> * **Bias Tebakan (%):** Jika angkanya **negatif besar** (seperti −30%), artinya model terlalu pelit memesan stok sehingga rak sering kosong.

| Model AI | Error Prediksi (WAPE) ↓ | RMSE ↓ | Kemiripan Pola (R²) ↑ | Bias Tebakan (%) | Error di Hari Tanpa Kosong ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **🏆 StockLens Hybrid Ensemble (LGB+XGB+DL)** | **33.08%** | **0.8530** | **83.96%** (0.8396) | **−13.13%** | **29.48%** |
| LightGBM (*Stockout-Aware*) | 33.99% | 0.8920 | 82.46% (0.8246) | −16.33% | 29.74% |
| Apache Spark MLlib GBT (*Distributed*) | 34.32% | 0.8926 | 82.44% (0.8244) | −3.25% | 33.85% |
| XGBoost (*Stockout-Aware*) | 34.70% | 0.9615 | 79.63% (0.7963) | −16.42% | 30.59% |
| PyTorch DeepNet (*Deep Learning*) | 34.76% | 0.8689 | 83.36% (0.8336) | **−2.11%** | 34.49% |
| *LightGBM Naive — Cara Lama (Baseline)* | *40.23%* | *1.0891* | *73.86% (0.7386)* | *−30.42%* | *32.04%* |

---

## 💰 Dampak Nyata dalam Rupiah (Simulasi 7 Hari di 898 Toko)

Asumsi wajar produk segar supermarket: untung bersih **Rp 6.500/unit** jika terjual, dan rugi **Rp 11.000/unit** jika tidak laku lalu busuk.

| Model AI | Rugi Barang Busuk (Juta Rp) | Untung Hilang / Kosong (Juta Rp) | Total Kerugian 7 Hari (Juta Rp) ↓ | Ketersediaan Rak (Fill Rate) ↑ |
| :--- | ---: | ---: | ---: | ---: |
| **🏆 StockLens Hybrid Ensemble** | 567.74 | 777.03 | **Rp 1.344,77 Juta** | **76.90%** |
| LightGBM (*Stockout-Aware*) | 502.72 | 846.13 | Rp 1.348,86 Juta | 74.84% |
| XGBoost (*Stockout-Aware*) | 520.30 | 859.78 | Rp 1.380,08 Juta | 74.44% |
| *LightGBM Naive — Cara Lama* | *279.09* | *1.188.19* | *Rp 1.467,29 Juta* | *64.67%* |
| Spark MLlib GBT (*Distributed*) | 884.28 | 631.70 | Rp 1.515,98 Juta | 81.22% |
| PyTorch DeepNet (*Deep Learning*) | 929.20 | 620.19 | Rp 1.549,38 Juta | 81.56% |

---

## ✅ Kesimpulan Analisis (Ringkasan Mudah Dipahami)

1. **Masalahnya Nyata & Terselesaikan:** Cara lama yang hanya melihat struk kasir terbukti keliru menebak **30,4% terlalu rendah** karena tertipu rak yang keburu kosong. Dengan metode *Stockout-Aware* + *Hybrid AI*, **kesalahan prediksi berkurang 17,8%** (WAPE turun dari 40,23% → 33,08%).
2. **Hemat Miliaran Rupiah di Dunia Nyata:** Dibanding cara lama, **StockLens Hybrid Ensemble** menghemat kerugian stok sebesar **Rp 122,52 Juta per minggu (~Rp 6,37 Miliar per tahun)** pada skala 898 cabang, sekaligus menaikkan ketersediaan produk segar di rak dari **64,67% → 76,90% (+12,23%)**.
3. **Wawasan Operasional Langsung untuk Manajer Toko:**
   * **Jadwal Isi Ulang Siang (*Mid-Day Restock*):** Puncak belanja terjadi **pukul 09:00 pagi**, sedangkan rak paling sering kosong sore–malam → supermarket disarankan menjadwalkan pengisian ulang rak sekitar **pukul 13:00–15:00**.
   * **Prioritas Pasokan Wilayah:** Wilayah dengan persentase permintaan hilang tertinggi perlu diprioritaskan alokasi gudangnya terlebih dahulu.
   * **Sinkronisasi Promo & Cuaca:** Kombinasi promo + akhir pekan + hujan memicu lonjakan permintaan yang harus langsung masuk ke sistem pemesanan.
4. **Siap Diterapkan di Industri:** Pipeline ini dibangun dengan standar industri (**Apache Spark + Parquet + Hybrid ML/DL**) sehingga dapat diintegrasikan ke mesin kasir (POS), data cuaca harian (BMKG), dan sistem gudang (ERP) supermarket modern setiap malam untuk mencetak daftar belanja stok pagi otomatis.

---

## 📈 Cuplikan Visualisasi Utama

<p align="center">
  <img src="reports/figures/01_daily_demand_vs_stockout.png" alt="Permintaan Asli vs Penjualan Tercatat" width="90%">
</p>
<p align="center">
  <img src="reports/figures/09_specific_product_forecasts.png" alt="Prediksi 7 Hari untuk 4 Produk Spesifik" width="90%">
</p>
<p align="center">
  <img src="reports/figures/05_model_comparison_benchmark.png" alt="Perbandingan 6 Model AI" width="90%">
</p>
<p align="center">
  <img src="reports/figures/08_supermarket_business_impact.png" alt="Dampak Finansial Supermarket" width="90%">
</p>

Seluruh **9 grafik beresolusi tinggi (200 DPI)** tersimpan di [`reports/figures/`](reports/figures/).

---

## 📁 Struktur Folder Proyek

```text
stocklens-spark/
├── dashboard/
│   └── app.py                           # Dashboard interaktif 5 halaman + Simulator Restock Besok
├── notebooks/
│   └── 01_stocklens_end_to_end_analysis.ipynb  # Notebook analisis lengkap berbahasa mudah dipahami
├── reports/
│   ├── figures/                         # 8 grafik publikasi (200 DPI PNG) siap masuk laporan
│   └── metrics/                         # Ringkasan audit, komparasi model, & rekomendasi toko-produk
├── scripts/
│   ├── download_data.py                 # Unduh otomatis 4,85 juta baris dataset FreshRetailNet-50K
│   └── run_all.py                       # Jalankan seluruh pipeline dari awal sampai akhir
├── src/
│   ├── config.py                        # Pengaturan path, Java 17, & parameter biaya supermarket
│   ├── etl/
│   │   └── spark_pipeline.py            # Apache Spark ETL, pemulihan stockout, & 58 fitur AI
│   ├── models/
│   │   ├── metrics.py                   # Perhitungan akurasi & simulasi untung-rugi supermarket
│   │   ├── train_spark_mllib.py         # Model terdistribusi Apache Spark MLlib
│   │   └── train_ml_dl.py               # LightGBM, XGBoost, PyTorch DeepNet, & Hybrid Ensemble
│   └── visualization/
│       └── generate_charts.py           # Pembuat 8 grafik otomatis
├── requirements.txt
└── README.md
```

---

## 🚀 Cara Menjalankan Proyek

### 1. Prasyarat
* **Python 3.10–3.12** (disarankan 3.12)
* **Java 17 (OpenJDK 17)** untuk menjalankan Apache Spark 3.5:
  * macOS: `brew install openjdk@17 libomp`
  * Ubuntu/Debian: `sudo apt install openjdk-17-jdk`

### 2. Instalasi
```bash
git clone https://github.com/RanzyahAdinata/stocklens-spark.git
cd stocklens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Langsung Buka Dashboard Interaktif *(Paling Cepat — Tanpa Perlu Menunggu Training)*
> Semua hasil analitik & metrik sudah tersimpan di `reports/metrics/`, sehingga dashboard dapat langsung dibuka dan didemokan:
```bash
streamlit run dashboard/app.py
```

### 4. Menjalankan Ulang Seluruh Pipeline Big Data & AI dari Nol
```bash
python scripts/run_all.py
```
Atau per tahap:
```bash
python scripts/download_data.py          # 1. Unduh dataset 4,85 juta baris
python src/etl/spark_pipeline.py         # 2. Olah Big Data dengan Apache Spark
python src/models/train_spark_mllib.py   # 3. Latih Spark MLlib GBT (terdistribusi)
python src/models/train_ml_dl.py         # 4. Latih LightGBM, XGBoost, PyTorch & Hybrid
python src/visualization/generate_charts.py  # 5. Buat 8 grafik laporan
```

---

## 📄 Sumber Dataset
* **FreshRetailNet-50K** oleh Dingdong Maicai (`Dingdong-Inc/FreshRetailNet-50K`, Hugging Face Datasets).
