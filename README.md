# SentiLens-Spark 💬⚡

**Analisis Sentimen & Pola Perilaku Pelanggan E-Commerce Indonesia (Shopee, Tokopedia, Lazada, Blibli — Update Desember 2026) Berbasis Apache Spark, Machine Learning, dan PyTorch Deep Learning**

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20AI%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 1:** Analisis Sentimen Pelanggan (*Customer Sentiment & Behavior Analytics*)  
> **Cakupan Data:** **160.607 ulasan asli Bahasa Indonesia** dari **4 platform e-commerce terbesar Indonesia** (**Shopee, Tokopedia, Lazada, dan Blibli**), termasuk **57.748 ulasan live tahun 2026 (update sampai 20 Desember 2026)**!

---

## 🎯 Program Ini Buat Apa? (Penjelasan Sederhana untuk Orang Awam)

Setiap hari, platform e-commerce Indonesia seperti **Shopee, Tokopedia, Lazada, dan Blibli** menerima puluhan ribu ulasan dari pembeli dalam bahasa sehari-hari yang penuh singkatan dan bahasa gaul (*"apk lemot bgt"*, *"kurir lama nyasar"*, *"barang ori mantul"*). Mustahil membaca semuanya secara manual!

**SentiLens-Spark** membantu manajemen e-commerce dan penjual online secara otomatis:
1. **Mengumpulkan & mengolah 160.607 ulasan asli Indonesia (update Desember 2026)** secara cepat menggunakan **Apache Spark (PySpark)** — membersihkan teks, menerjemahkan bahasa gaul/slang Indonesia, dan memetakan **6 aspek keluhan nyata** (*Aplikasi & Teknis, Pengiriman & Kurir, Produk & Kemasan, Pembayaran & Refund, Harga & Promo, Layanan CS & Penjual*).
2. **Melatih & membandingkan 7 model AI** (Apache Spark MLlib terdistribusi, TF-IDF Naive Bayes, Logistic Regression, LinearSVC, PyTorch Deep Learning, hingga **SentiLens Hybrid Ensemble** dengan akurasi **87,55%**).
3. **Menyediakan Dashboard Interaktif + Tes AI *Real-Time*:** Siapa pun bisa langsung mengetik kalimat ulasan Bahasa Indonesia di dashboard (atau mengunggah file CSV ulasan tokonya sendiri) dan langsung melihat hasil **Sentimen (Positif/Netral/Negatif) + Aspek Keluhan + Rekomendasi Aksi Otomatis**!

---

## 📊 Hasil Analisis Utama E-Commerce Indonesia (Update Desember 2026)

### 1. Perbandingan Sentimen 4 Platform E-Commerce Terbesar Indonesia
Dari **120.609 ulasan unik bersih** yang diproses di Apache Spark SQL:

| Platform E-Commerce | Total Ulasan Bersih | Rata-rata Bintang | Positif (★ 4–5) | Netral (★ 3) | Negatif (★ 1–2) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **Tokopedia** | 57.679 | ★ **3.74** | **68.1%** | 5.5% | 26.4% |
| **Blibli** | 20.432 | ★ **3.69** | **65.7%** | 4.6% | 29.8% |
| **Shopee** | 21.231 | ★ 3.33 | 55.6% | 5.0% | 39.4% |
| **Lazada** | 21.267 | ★ 3.16 | 50.3% | 6.8% | **42.9%** |

<p align="center">
  <img src="reports/figures/01_platform_sentiment_comparison.png" alt="Perbandingan Sentimen 4 E-Commerce Indonesia" width="90%">
</p>

### 2. Apa yang Paling Dikeluhkan & Disukai Pembeli Indonesia? (6 Aspek Perilaku)

| Aspek Layanan | Total Dibahas | Jumlah Keluhan Negatif | % Negatif ↓ | % Positif ↑ | Makna Bisnis |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Pembayaran & Refund** | 11.409 | 7.901 | **69.3%** | 24.2% | Rasio kekecewaan **paling tinggi** (isu refund, COD, paylater) |
| **Aplikasi & Teknis** | 20.531 | **12.642** | **61.6%** | 31.9% | Volume keluhan **terbanyak #1** (lemot, berat, bug pasca update) |
| **Harga & Promo** | 17.442 | 7.394 | 42.4% | 51.5% | Keluhan soal biaya admin & syarat voucher gratis ongkir |
| **Pengiriman & Kurir** | 30.882 | **12.621** | 40.9% | 52.5% | Volume keluhan **terbanyak #2** (paket telat/nyasar) |
| **Layanan CS & Penjual** | 18.240 | 7.372 | 40.4% | 55.0% | Kecepatan respon CS & komplain penjual |
| **Produk & Kemasan** | **43.777** | 9.255 | 21.1% | **73.9%** | Sumber **kepuasan terbesar** (barang ori, sesuai, packing rapi) |

<p align="center">
  <img src="reports/figures/02_six_aspect_complaints.png" alt="6 Aspek Keluhan Pembeli Indonesia" width="90%">
</p>

---

## 🏗️ Arsitektur Sistem Big Data + AI

```mermaid
flowchart LR
    A["160.607 Ulasan Asli Indonesia\nShopee · Tokopedia · Lazada · Blibli\n(Update s/d 20 Des 2026)"] --> B["Apache Spark (PySpark)\nCleaning, Normalisasi Slang ID,\nDeduplikasi & Tagging 6 Aspek"]
    B --> C["Spark SQL Analytics\nPerbandingan Platform,\nPeta Keluhan & Tren 2026"]
    B --> D1["Spark MLlib (Distributed)\nLogisticRegression & NaiveBayes"]
    B --> D2["TF-IDF (1–2 Gram) ML\nNaive Bayes · LogReg · LinearSVC"]
    B --> D3["PyTorch Deep Learning\nEmbeddingBag + Residual MLP"]
    D2 --> E["SentiLens Hybrid Ensemble\n(45% SVM + 35% LogReg + 20% PyTorch)"]
    D3 --> E
    E --> F["Streamlit Dashboard\n+ Tes AI Real-Time & Upload CSV"]
```

---

## 🧠 Mengapa Saya Memilih 7 Model AI Ini? (Penjelasan Teknis Sederhana)

| Model AI | Cara Kerja Singkat | Akurasi Uji ↓ | Weighted-F1 | Macro-F1 | Waktu Latih |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **🏆 SentiLens Hybrid Ensemble (SVM+LogReg+PyTorch)** | Menggabungkan 3 model terbaik agar keputusan lebih stabil & akurat | **87.55%** | **85.39%** | 60.61% | 10.4 dtk |
| TF-IDF + LinearSVC (*Calibrated SVM*) | Mencari garis pemisah paling tegas di 57.587 fitur frasa Indonesia | 87.42% | 85.08% | 59.72% | 1.7 dtk |
| TF-IDF + Logistic Regression | Model linear yang sangat cepat dan mudah ditafsirkan bobot katanya | 87.37% | **85.40%** | 61.24% | 2.2 dtk |
| TF-IDF + Multinomial Naive Bayes | Baseline probabilistik klasik yang super cepat | 87.20% | 84.92% | 59.28% | 0.01 dtk |
| PyTorch DeepNet (*Word-Embedding Neural Net*) | **Deep Learning** yang mempelajari makna kata Bahasa Indonesia — terbaik pada kelas Netral! | 85.43% | 85.19% | **65.11%** | 6.5 dtk |
| Apache Spark MLlib — Logistic Regression (*Distributed*) | NLP terdistribusi langsung di dalam mesin Big Data Apache Spark | 84.46% | 82.66% | 59.59% | 4.9 dtk |
| Apache Spark MLlib — Naive Bayes (*Distributed*) | Baseline NLP probabilistik terdistribusi di Apache Spark | 81.65% | 82.80% | 63.67% | 0.9 dtk |

<p align="center">
  <img src="reports/figures/06_model_comparison_benchmark.png" alt="Perbandingan 7 Model AI" width="90%">
</p>

---

## ✅ Kesimpulan Analisis (Mudah Dipahami untuk Dunia Nyata)

1. **Akurasi Tinggi pada Bahasa Gaul Indonesia:** Melalui normalisasi slang di **Apache Spark** dan penggabungan **SVM + Logistic Regression + PyTorch Deep Learning**, **SentiLens Hybrid Ensemble** mencapai akurasi **87,55%** pada 23.889 ulasan uji Bahasa Indonesia.
2. **Akar Masalah Terbesar E-Commerce Indonesia (2026):** Pembeli Indonesia umumnya **puas dengan produknya (73,9% positif)**, tetapi paling sering kecewa pada **Pembayaran & Refund (69,3% negatif)**, **Aplikasi Lemot/Bug (61,6% negatif)**, dan **Pengiriman/Kurir (12.621 keluhan)**.
3. **Langsung Berguna & Siap Diterapkan:** Sistem ini bisa langsung dipakai untuk **Auto-Ticket Routing CS** (meneruskan komplain refund/penipuan ke tim prioritas dalam hitungan detik), **deteksi dini bug aplikasi pasca update**, dan **pemantauan reputasi penjual/kurir secara real-time**.

---

## 🚀 Cara Menjalankan Proyek

### 1. Instalasi
```bash
git clone https://github.com/RanzyahAdinata/sentilens-spark.git
cd sentilens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Untuk Apache Spark 3.5, pastikan Java 17 terpasang — macOS: `brew install openjdk@17`.)*

### 2. Langsung Jalankan Dashboard + Tes AI Real-Time *(Paling Cepat!)*
> Model prediksi real-time (`models_artifacts/sentilens_live_pipeline.joblib`) dan hasil analitik sudah disertakan di repo, jadi dashboard & fitur ketik ulasan langsung bisa dijalankan:
```bash
streamlit run dashboard/app.py
```

### 3. Menjalankan Ulang Seluruh Pipeline (Unduh Ulasan Live Terbaru + Spark + Training + Grafik)
```bash
python scripts/run_all.py
```

---

## 📄 Sumber Data
* **Ulasan Live Google Play Store Indonesia (2025–20 Desember 2026):** Shopee (`com.shopee.id`), Tokopedia (`com.tokopedia.tkpd`), Lazada (`com.lazada.android`), dan Blibli (`blibli.mobile.commerce`).
* **Ulasan Produk Tokopedia Indonesia:** `farhamu/tokopedia-product-reviews-2019` (Hugging Face Datasets, 40.607 ulasan produk).
