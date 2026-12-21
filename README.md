# StockLens-Spark 🛒⚡

**Sistem AI & Big Data (Apache Spark) untuk Memprediksi Permintaan Produk Supermarket di Masa Depan (33 Kategori Produk Nyata · 22 Kota Nyata)**

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-2E8B57)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard%20Interaktif-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 2:** Prediksi Permintaan Pasar (*Market Demand Forecasting*)  
> **Konteks Bisnis Nyata:** Jaringan Supermarket & Ritel Modern Multi-Cabang (contoh: Super Indo, Ranch Market, Hypermart, Alfamidi)

---

## 🎯 Program Ini Buat Apa? (Penjelasan Sederhana untuk Orang Awam)

Setiap dua minggu, pengelola jaringan supermarket modern harus menjawab satu pertanyaan krusial:
> **"16 hari ke depan, produk apa saja (Bahan Pokok, Minuman, Sayur & Buah, Susu, Roti, Daging, dll.) yang paling dicari pembeli, di kota mana, dan berapa banyak stok yang harus disiapkan?"**

* Jika **pesan terlalu banyak** → barang menumpuk, biaya simpan tinggi, dan produk segar cepat busuk (*overstock / food waste*).
* Jika **pesan terlalu sedikit** → rak kosong saat akhir pekan atau tanggal gajian → pembeli pindah ke kompetitor (*lost sales*).
* **Cara lama** biasanya hanya merata-ratakan penjualan bulan lalu — akibatnya selalu meleset saat akhir pekan, tanggal gajian, hari libur, atau saat ada promo besar.

**StockLens-Spark** menyelesaikan masalah tersebut dengan:
1. Mengolah **3,03 juta baris data transaksi asli** dari **6 tabel relasional** (transaksi, daftar 54 cabang di **22 kota nyata**, promo, hari libur nasional/daerah, harga minyak, dan jumlah pengunjung) menggunakan **Apache Spark (PySpark)**.
2. Melatih dan membandingkan **6 metode AI** (Cara Lama Non-AI, **Apache Spark MLlib**, **LightGBM**, **XGBoost**, **PyTorch Deep Learning**, dan **StockLens Hybrid Ensemble**).
3. Menghasilkan **prediksi permintaan 16 hari masa depan yang sesungguhnya (`16–31 Agustus 2017`)** untuk seluruh **33 kategori produk nyata** di **22 kota nyata**, lengkap dengan **rekomendasi aksi stok** (*Tambah / Pertahankan / Kurangi*).

---

## 🔥 Jawaban Langsung: Top 8 Produk Supermarket Paling Dicari 16 Hari ke Depan

Berikut hasil prediksi **StockLens Hybrid Ensemble** untuk periode **16–31 Agustus 2017** di seluruh 54 cabang supermarket:

| Peringkat | Nama Produk Supermarket | Kategori Asli | Perkiraan Permintaan 16 Hari ke Depan | Perubahan vs 16 Hari Lalu | Rekomendasi Stok AI |
| :---: | :--- | :--- | ---: | ---: | :--- |
| 1 | **Bahan Pokok / Sembako** | `GROCERY I` | **3.692.168 unit** | −7.2% | 🟡 Kurangi Pesanan Sedikit |
| 2 | **Minuman Kemasan** | `BEVERAGES` | **2.854.968 unit** | −5.0% | 🟡 Kurangi Pesanan Sedikit |
| 3 | **Sayur & Buah Segar** | `PRODUCE` | **1.943.279 unit** | −1.7% | 🟢 Pertahankan Stok (Stabil) |
| 4 | **Perlengkapan Kebersihan** | `CLEANING` | **1.009.174 unit** | −5.3% | 🟡 Kurangi Pesanan Sedikit |
| 5 | **Susu & Produk Olahan** | `DAIRY` | **699.801 unit** | −2.9% | 🟢 Pertahankan Stok (Stabil) |
| 6 | **Roti & Kue Segar** | `BREAD/BAKERY` | **439.361 unit** | −5.9% | 🟡 Kurangi Pesanan Sedikit |
| 7 | **Daging Ayam & Unggas** | `POULTRY` | **304.497 unit** | −5.9% | 🟡 Kurangi Pesanan Sedikit |
| 8 | **Daging Sapi & Segar** | `MEATS` | **297.381 unit** | −7.4% | 🟡 Kurangi Pesanan Sedikit |

<p align="center">
  <img src="reports/figures/01_top_products_future_forecast.png" alt="Top 12 Produk Supermarket 16 Hari ke Depan" width="90%">
</p>
<p align="center">
  <img src="reports/figures/07_true_future_named_products.png" alt="Proyeksi 16 Hari Masa Depan Produk Nyata" width="90%">
</p>

---

## 🏗️ Arsitektur Sistem Big Data + AI

```mermaid
flowchart LR
    A["6 Tabel Data Supermarket\n3,03 Juta Baris\n22 Kota · 54 Toko · 33 Produk"] --> B["Apache Spark (PySpark)\nJoin 6 Tabel, Cleaning,\nImputasi & Normalisasi"]
    B --> C["Feature Store Parquet\n48 Fitur Bebas Bocor\n(Lag 16–56h, Promo, Libur, Gajian)"]
    C --> D1["Spark MLlib\nGBTRegressor (Distributed)"]
    C --> D2["LightGBM & XGBoost\n(Gradient Boosting)"]
    C --> D3["PyTorch DeepNet\n(Entity-Emb ResNet-MLP)"]
    D2 --> E["StockLens Hybrid Ensemble\n(47.8% LGB + 47.2% XGB + 5% DL)"]
    D3 --> E
    E --> F["Prediksi 16 Hari Masa Depan\nper Produk & Kota +\nDashboard Interaktif"]
```

---

## 🧠 Mengapa Saya Memilih 6 Algoritma Ini? (Teknis Dijelaskan Secara Mudah)

| Model AI | Penjelasan Sederhana Cara Kerjanya | Alasan Dipilih |
| :--- | :--- | :--- |
| **1. Cara Lama (Rata-rata 28 Hari)** | Hanya memakai rata-rata penjualan 1 bulan terakhir tanpa AI. | Sebagai **tolok ukur pembanding** untuk membuktikan seberapa besar manfaat AI. |
| **2. Apache Spark MLlib (`GBTRegressor`)** | Kumpulan pohon keputusan yang belajar secara **paralel/terdistribusi** langsung di dalam mesin Big Data Spark. | Membuktikan pemodelan AI bisa berjalan native di atas ekosistem Big Data Spark. |
| **3. LightGBM** | Algoritma *Gradient Boosting* super cepat yang sangat tajam membaca pola tabel (riwayat belanja + promo + tanggal gajian). | Sangat akurat dan cepat pada jutaan baris data ritel. |
| **4. XGBoost** | Algoritma *Gradient Boosting* dengan regularisasi kuat agar tidak mudah menebak berlebihan (*overfitting*). | Menjadi pembanding kuat sekaligus penyeimbang *ensemble*. |
| **5. PyTorch DeepNet (*Entity-Embedding ResNet*)** | Jaringan saraf tiruan (**Deep Learning**) yang mempelajari karakteristik unik 33 produk & 22 kota secara otomatis. | Memenuhi pendekatan Deep Learning dan menambah keragaman pola non-linear. |
| **6. StockLens Hybrid Ensemble *(Utama)*** | Menggabungkan 3 AI terbaik (**47,8% LightGBM + 47,2% XGBoost + 5,0% PyTorch**) ibarat rapat 3 ahli sebelum memesan stok. | Menghasilkan **RMSLE terbaik (0,4088)** dan **biaya kerugian inventori paling rendah**! |

---

## 🏆 Bukti Akurasi & Penghematan Rupiah (Uji 16 Hari Out-of-Sample)

| Model AI | Error Prediksi (WAPE) ↓ | RMSLE ↓ | Kemiripan Pola (R²) ↑ | Total Kerugian Salah Stok 16 Hari ↓ | Ketersediaan Rak (Fill Rate) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **🏆 StockLens Hybrid Ensemble (LGB+XGB+DL)** | **15.01%** | **0.4088** | **96.06%** | **Rp 14,22 Miliar** | **93.06%** |
| LightGBM (*Gradient Boosting*) | **14.94%** | 0.4128 | **96.20%** | Rp 14,32 Miliar | **93.50%** |
| XGBoost (*Histogram Boosting*) | 15.26% | 0.4091 | 95.90% | Rp 14,39 Miliar | 92.79% |
| PyTorch DeepNet (*Deep Learning*) | 20.37% | 0.5135 | 92.37% | Rp 18,76 Miliar | 89.24% |
| Apache Spark MLlib GBT (*Distributed*) | 21.28% | 0.4341 | 91.86% | Rp 19,68 Miliar | 88.94% |
| *Cara Lama (Rata-rata 28 Hari — Non-AI)* | *21.20%* | *0.5502* | *93.34%* | *Rp 20,22 Miliar* | *90.54%* |

<p align="center">
  <img src="reports/figures/04_model_comparison_benchmark.png" alt="Perbandingan 6 Model AI" width="90%">
</p>
<p align="center">
  <img src="reports/figures/08_supermarket_business_impact.png" alt="Simulasi Penghematan Supermarket" width="90%">
</p>

---

## ✅ Kesimpulan Analisis (Mudah Dipahami untuk Pengambil Keputusan)

1. **Akurasi Tinggi & Jauh Mengalahkan Cara Lama:** **StockLens Hybrid Ensemble** menurunkan kesalahan prediksi dari **21,20% (cara lama) → 15,01%** (pengurangan error hampir **30%**) dengan tingkat kemiripan terhadap penjualan asli mencapai **96,06%** ($R^2 = 0.9606$).
2. **Hemat Miliaran Rupiah di Dunia Nyata:** Pada simulasi 54 cabang supermarket di 22 kota, penggunaan **StockLens-Spark** menghemat biaya salah stok sebesar **Rp 6,00 Miliar per 16 hari (~Rp 136,9 Miliar per tahun)** dibanding cara lama, sekaligus menaikkan ketersediaan rak dari **90,54% → 93,06%**.
3. **Jelas Produk & Wilayah yang Harus Diprioritaskan:** Untuk 16 hari ke depan, 3 produk bervolume terbesar adalah **Bahan Pokok/Sembako**, **Minuman Kemasan**, dan **Sayur & Buah Segar**, dengan **Kota Quito** sebagai pusat permintaan terbesar. Permintaan selalu melonjak saat **akhir pekan (Sabtu–Minggu)**, **hari libur nasional**, dan **tanggal gajian (tgl 1, 15, 30)**.
4. **Siap Diterapkan di Industri:** Karena seluruh ETL berjalan di **Apache Spark** dengan fitur bebas kebocoran data 16 hari, sistem ini dapat langsung disambungkan ke mesin kasir (POS) dan sistem gudang (ERP) jaringan supermarket modern untuk mencetak jadwal pengiriman 2 minggu ke depan secara otomatis.

---

## 🚀 Cara Menjalankan Proyek

### 1. Instalasi
```bash
git clone https://github.com/RanzyahAdinata/stocklens-spark.git
cd stocklens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Untuk Apache Spark 3.5, pastikan Java 17 terpasang — macOS: `brew install openjdk@17 libomp`.)*

### 2. Langsung Buka Dashboard Interaktif *(Paling Cepat)*
```bash
streamlit run dashboard/app.py
```

### 3. Menjalankan Ulang Seluruh Pipeline Big Data & AI dari Awal
```bash
python scripts/run_all.py
```

---

## 📄 Sumber Dataset
* **Corporación Favorita Store Sales** (`t4tiana/store-sales-time-series-forecasting`, Hugging Face Datasets — 6 tabel relasional, 3.029.400 baris transaksi).
