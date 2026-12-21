# SentiLens-Spark 💬⚡

**Analisis Sentimen & Pola Perilaku Pelanggan E-Commerce Indonesia (Shopee, Tokopedia, Lazada, Blibli — Update Desember 2026) Berbasis Apache Spark, Machine Learning, dan PyTorch Deep Learning**

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20AI%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 1:** Analisis Sentimen Pelanggan (*Customer Sentiment & Behavior Analytics*)  
> **Skala Data:** **160.607 ulasan asli Bahasa Indonesia** dari **4 platform e-commerce terbesar Indonesia** (**Shopee, Tokopedia, Lazada, dan Blibli**), termasuk **57.748 ulasan live tahun 2026 (update sampai 20 Desember 2026)**.

---

## 🎯 Latar Belakang & Solusi yang Saya Bangun (Bahasa Mudah)

Setiap hari, platform belanja online di Indonesia menerima puluhan ribu ulasan pelanggan dalam bahasa sehari-hari yang penuh singkatan dan bahasa gaul (*"apk lemot bgt"*, *"kurir lama nyasar"*, *"barang ori mantul"*). Membaca semuanya secara manual tidak mungkin dilakukan, padahal di dalam ulasan tersebut tersimpan **keluhan paling mendesak** yang bisa membuat pelanggan pindah ke kompetitor.

Melalui **SentiLens-Spark**, saya merancang solusi *end-to-end* yang langsung bisa dipakai di dunia nyata:
1. **Pengolahan Big Data dengan Apache Spark (`PySpark`):** Saya mengolah **160.607 ulasan asli Indonesia (update 20 Desember 2026)** secara terdistribusi — membersihkan simbol/emoji, menormalkan bahasa gaul Indonesia (*ga/gak → tidak, bgt → banget, apk → aplikasi*), menghapus duplikat, lalu menandai **6 aspek perilaku pelanggan** (*Aplikasi & Teknis, Pengiriman & Kurir, Produk & Kemasan, Pembayaran & Refund, Harga & Promo, Layanan CS & Penjual*).
2. **Pemodelan & Komparasi 7 Model AI:** Saya membandingkan model Big Data terdistribusi (**Apache Spark MLlib**), **Machine Learning NLP** (*Naive Bayes, Logistic Regression, LinearSVC*), **Deep Learning** (**PyTorch Word-Embedding Neural Net**), dan **SentiLens Hybrid Ensemble** hingga mencapai akurasi **87,55%**.
3. **Deliver Solusi Nyata (*Dashboard Interaktif + Tes AI Real-Time*):** Saya membangun dashboard Streamlit 5 halaman agar orang awam maupun tim manajemen bisa langsung **mengetik kalimat ulasan Bahasa Indonesia** (atau mengunggah file CSV ulasan tokonya sendiri) dan seketika mendapatkan **Sentimen + Aspek Keluhan + Rekomendasi Aksi Otomatis**.

---

## 🏗️ Arsitektur Sistem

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

## 📊 Hasil Analisis Utama E-Commerce Indonesia (Update Desember 2026)

### 1. Perbandingan Sentimen 4 Platform E-Commerce Indonesia
Dari **120.609 ulasan unik bersih** hasil pemrosesan Apache Spark SQL:

| Platform E-Commerce | Ulasan Bersih | Rata-rata Bintang | Positif (★ 4–5) | Netral (★ 3) | Negatif (★ 1–2) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **Tokopedia** | 57.679 | ★ **3.74** | **68.1%** | 5.5% | 26.4% |
| **Blibli** | 20.432 | ★ **3.69** | **65.7%** | 4.6% | 29.8% |
| **Shopee** | 21.231 | ★ 3.33 | 55.6% | 5.0% | 39.4% |
| **Lazada** | 21.267 | ★ 3.16 | 50.3% | 6.8% | **42.9%** |

<p align="center">
  <img src="reports/figures/01_platform_sentiment_comparison.png" alt="Perbandingan Sentimen 4 E-Commerce Indonesia" width="90%">
</p>

### 2. Peta 6 Aspek Keluhan & Kepuasan Pelanggan Indonesia

| Aspek Layanan | Total Dibahas | Keluhan Negatif | % Negatif ↓ | % Positif ↑ | Interpretasi Bisnis |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Pembayaran & Refund** | 11.409 | 7.901 | **69.3%** | 24.2% | Rasio kekecewaan **tertinggi** (isu refund, COD, paylater) |
| **Aplikasi & Teknis** | 20.531 | **12.642** | **61.6%** | 31.9% | Volume keluhan **terbanyak #1** (lemot, berat, error pasca-update) |
| **Harga & Promo** | 17.442 | 7.394 | 42.4% | 51.5% | Sorotan pada biaya admin & syarat voucher gratis ongkir |
| **Pengiriman & Kurir** | 30.882 | **12.621** | 40.9% | 52.5% | Volume keluhan **terbanyak #2** (paket terlambat/nyasar) |
| **Layanan CS & Penjual** | 18.240 | 7.372 | 40.4% | 55.0% | Kecepatan tanggapan CS & penyelesaian komplain penjual |
| **Produk & Kemasan** | **43.777** | 9.255 | 21.1% | **73.9%** | Sumber **kepuasan terbesar** pembeli Indonesia |

<p align="center">
  <img src="reports/figures/02_six_aspect_complaints.png" alt="6 Aspek Keluhan Pembeli Indonesia" width="90%">
</p>

### 3. Identifikasi Pola Perilaku Pelanggan per E-Commerce (K-Means Clustering AI)
Selain klasifikasi sentimen (*Supervised*), saya juga membangun model *Unsupervised AI* (**K-Means Clustering**) pada 120.609 ulasan untuk mengidentifikasi **4 Persona Perilaku Pelanggan** di masing-masing e-commerce:

| Persona Perilaku (K-Means AI) | Porsi Total | Rata-rata Bintang | Panjang Ulasan | Dominan di Platform |
| :--- | :---: | :---: | :---: | :--- |
| **📦 Pembeli Fokus Kualitas Produk** | 39.2% | ★ 4.02 | 6.5 kata | **Blibli (51.7%)**, Shopee (45.2%) |
| **😊 Promoter Puas & Loyal** | 27.1% | ★ **4.39** | 10.6 kata | **Tokopedia (41.1%)** |
| **📱 Pengeluh Teknis & Aplikasi** | 19.8% | ★ **1.70** | **27.0 kata** | **Lazada (26.1%)**, **Shopee (25.6%)** |
| **🚚 Pengeluh Pengiriman & Layanan** | 13.9% | ★ 3.25 | 18.6 kata | **Lazada (17.5%)**, Blibli (15.3%) |

* **Pola Perilaku Menulis Universal:** Di seluruh 4 platform e-commerce Indonesia, **pelanggan yang kecewa menulis 2,3× lebih panjang** (rata-rata **20–22 kata**) dibanding pelanggan yang puas (**8–10 kata**), sementara pemicu pujian #1 di semua platform adalah **Produk & Kemasan**, sedangkan pemicu keluhan terbanyak adalah **Aplikasi & Teknis** (Tokopedia, Shopee, Blibli) dan **Pengiriman & Kurir** (Lazada).

<p align="center">
  <img src="reports/figures/09_customer_behavior_segments_per_platform.png" alt="Segmentasi 4 Persona Perilaku Pelanggan per E-Commerce" width="90%">
</p>

---

## 🧠 Evaluasi 7 Model AI & Alasan Pemilihan Algoritma

Saya melatih dan menguji **7 model AI** secara adil pada **23.889 ulasan uji Bahasa Indonesia** (20% data yang tidak pernah dilihat saat training):

| Model AI | Alasan Saya Memilih Algoritma Ini | Akurasi ↑ | Weighted-F1 ↑ | Macro-F1 ↑ | Waktu Latih |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **🏆 SentiLens Hybrid Ensemble** | Menggabungkan ketajaman 2 model linear (*SVM* 45% + *LogReg* 35%) dan fleksibilitas *Deep Learning* (*PyTorch* 20%) | **87.55%** | **85.39%** | 60.61% | 10.4 dtk |
| TF-IDF + LinearSVC (*Calibrated SVM*) | Standar emas NLP teks berdimensi tinggi (57.587 frasa 1–2 kata) dengan pemisah margin optimal | 87.42% | 85.08% | 59.72% | 1.7 dtk |
| TF-IDF + Logistic Regression | Cepat, probabilistik, dan bobot tiap kata/frasa mudah ditafsirkan untuk menjelaskan keputusan AI | 87.37% | **85.40%** | 61.24% | 2.2 dtk |
| TF-IDF + Multinomial Naive Bayes | Baseline probabilistik klasik untuk mengukur seberapa besar peningkatan model yang lebih modern | 87.20% | 84.92% | 59.28% | 0.01 dtk |
| PyTorch DeepNet (*Word-Embedding*) | **Deep Learning** yang mempelajari makna kata secara padat (*dense embedding*) + *class weighting* → terbaik di kelas Netral | 85.43% | 85.19% | **65.11%** | 6.5 dtk |
| Apache Spark MLlib — Logistic Regression | Membuktikan klasifikasi teks bisa berjalan **terdistribusi penuh** langsung di dalam mesin Big Data Spark | 84.46% | 82.66% | 59.59% | 4.9 dtk |
| Apache Spark MLlib — Naive Bayes | Baseline NLP probabilistik terdistribusi langsung di Spark MLlib | 81.65% | 82.80% | 63.67% | 0.9 dtk |

### Analisis Per Kelas Sentimen & Evaluasi Kritis (*Error Analysis*)
Pada model terbaik **SentiLens Hybrid Ensemble** (23.889 data uji):

| Kelas Sentimen | Jumlah Data Uji | Precision (%) | Recall (%) | F1-Score (%) | Catatan Evaluasi Saya |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Positif (★ 4–5)** | 14.869 | **90.88%** | **93.92%** | **92.37%** | Sangat akurat menangkap pujian produk & layanan |
| **Negatif (★ 1–2)** | 7.719 | **82.04%** | **89.69%** | **85.69%** | Sangat kuat mendeteksi komplain kritis pelanggan (Recall ~90%!) |
| **Netral (★ 3)** | 1.301 *(5,4%)* | 31.33% | 2.00% | 3.76% | Paling menantang karena data sangat timpang (*imbalanced*) & sering berisi campuran pujian + keluhan dalam satu kalimat |

> **Transparansi Ilmiah:** Untuk mengatasi ketimpangan kelas Netral, saya menerapkan *class weighting* pada **PyTorch DeepNet** sehingga *Macro-F1* meningkat ke **65,11%**. Untuk pengembangan produksi lebih lanjut, akurasi kelas Netral dapat ditingkatkan lagi menggunakan *fine-tuning* **IndoBERT** pada GPU.

<p align="center">
  <img src="reports/figures/06_model_comparison_benchmark.png" alt="Perbandingan 7 Model AI" width="90%">
</p>

---

## ✅ Kesimpulan & Rekomendasi Aksi Nyata (Sudut Pandang Saya)

1. **Solusi Berhasil Menjawab Masalah Dunia Nyata:** Saya berhasil membuktikan bahwa kombinasi **Apache Spark** (olah 160.607 ulasan dalam 12,57 detik) dan **SentiLens Hybrid Ensemble** (akurasi **87,55%**, Recall keluhan negatif **89,69%**) mampu mengubah ratusan ribu ulasan berbahasa gaul Indonesia menjadi keputusan operasional dalam hitungan detik.
2. **Rekomendasi Spesifik Berdasarkan Data Nyata 2026 per Platform:**
   * **Tokopedia:** Prioritaskan perbaikan stabilitas **Aplikasi & Teknis (72,0% negatif, 7.299 ulasan)** dan transparansi proses **Pembayaran & Refund (77,3% negatif)**.
   * **Shopee:** Fokus utama pada ketepatan waktu **Pengiriman & Kurir (57,7% negatif, 4.331 ulasan)** serta percepatan penyelesaian **Pembayaran & Refund (62,7% negatif)**.
   * **Lazada:** Perlu perbaikan paling mendesak karena sentimen negatif tertinggi (**42,9%**), terutama pada **Pembayaran & Refund (68,7% negatif)** dan **Aplikasi & Teknis (67,1% negatif)**.
   * **Blibli:** Pertahankan kualitas produk yang sudah baik (65,7% positif), sambil memperbaiki **Pembayaran & Refund (61,8% negatif)** dan kecepatan **Layanan CS & Penjual (54,1% negatif)**.
3. **Implementasi Langsung di Industri:** Sistem ini siap diterapkan untuk **Auto-Ticket Routing CS** (tiket komplain *refund/penipuan* langsung masuk antrean prioritas), **Early Warning Bug Aplikasi** pasca-rilis versi baru, serta **audit kualitas kurir & penjual secara *real-time***.

---

## 📁 Struktur Direktori Proyek & Daftar 8 Grafik

```text
sentilens-spark/
├── dashboard/
│   └── app.py                               # Dashboard Streamlit 5 halaman + Tes AI Real-Time & Upload CSV
├── models_artifacts/
│   └── sentilens_live_pipeline.joblib       # Model ringan siap pakai (5,69 MB) untuk prediksi real-time
├── notebooks/
│   └── 01_sentilens_end_to_end_analysis.ipynb  # Notebook analisis lengkap ter-eksekusi (tabel & grafik tampil)
├── reports/
│   ├── figures/                             # 9 grafik publikasi (200 DPI PNG) siap masuk laporan 10–15 hal.
│   │   ├── 01_platform_sentiment_comparison.png
│   │   ├── 02_six_aspect_complaints.png
│   │   ├── 03_aspect_platform_heatmap.png
│   │   ├── 04_monthly_sentiment_trend_2026.png
│   │   ├── 05_top_predictive_phrases.png
│   │   ├── 06_model_comparison_benchmark.png
│   │   ├── 07_confusion_matrix_and_dl_curve.png
│   │   ├── 08_top_words_overview.png
│   │   └── 09_customer_behavior_segments_per_platform.png
│   └── metrics/                             # Audit JSON, evaluasi 7 model, metrik per kelas, & tabel Spark SQL
├── scripts/
│   ├── download_data.py                     # Pengambil 160k+ ulasan asli Indonesia (Play Store Live + HF)
│   └── run_all.py                           # Orchestrator menjalankan seluruh pipeline dari awal sampai akhir
├── src/
│   ├── config.py                            # Konfigurasi path, kamus slang Indonesia, & 6 aspek keluhan
│   ├── etl/
│   │   ├── text_cleaner.py                  # Pembersih teks & detektor 6 aspek (dipakai batch & real-time)
│   │   └── spark_pipeline.py                # Apache Spark ETL, normalisasi slang, & analitik Spark SQL
│   ├── models/
│   │   ├── metrics.py                       # Metrik klasifikasi (Accuracy, Weighted-F1, Macro-F1, CM)
│   │   ├── customer_behavior_clustering.py  # Unsupervised K-Means segmentasi 4 persona perilaku per platform
│   │   ├── train_spark_mllib.py             # Pelatihan NLP terdistribusi di Apache Spark MLlib
│   │   └── train_ml_dl.py                   # TF-IDF ML, PyTorch DeepNet, Hybrid Ensemble, & Live Predictor
│   └── visualization/
│       └── generate_charts.py               # Generator 8 grafik publikasi Bahasa Indonesia
├── requirements.txt
└── README.md
```

---

## 🚀 Panduan Lengkap Menjalankan Proyek

### 1. Prasyarat
* **Python 3.10–3.12** (disarankan 3.12)
* **Java 17 (OpenJDK 17)** untuk Apache Spark 3.5:
  * macOS: `brew install openjdk@17`
  * Ubuntu/Debian: `sudo apt install openjdk-17-jdk`
  * *(Catatan: `src/config.py` otomatis mendeteksi lokasi `JAVA_HOME` OpenJDK 17 di macOS.)*

### 2. Instalasi Environment
```bash
git clone https://github.com/RanzyahAdinata/sentilens-spark.git
cd sentilens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Langsung Jalankan Dashboard Interaktif + Tes AI Real-Time *(Paling Cepat)*
> Seluruh hasil analitik Spark SQL dan model prediksi *real-time* (`sentilens_live_pipeline.joblib`) sudah saya sertakan di repo, sehingga dashboard bisa langsung dijalankan tanpa menunggu training ulang:
```bash
streamlit run dashboard/app.py
```

### 4. Menjalankan Ulang Seluruh Pipeline Big Data & AI dari Nol
```bash
python scripts/run_all.py
```
Atau jalankan per tahap secara modular:
```bash
python scripts/download_data.py             # 1. Unduh 160k+ ulasan asli Indonesia (update terbaru)
python src/etl/spark_pipeline.py            # 2. Olah Big Data & 6 aspek keluhan di Apache Spark
python src/models/train_spark_mllib.py      # 3. Latih Spark MLlib (LogisticRegression & NaiveBayes)
python src/models/train_ml_dl.py            # 4. Latih TF-IDF ML, PyTorch DeepNet & Hybrid Ensemble
python src/visualization/generate_charts.py # 5. Generate 8 grafik resolusi tinggi ke reports/figures/
```

---

## 📄 Sumber Data
* **Ulasan Live Google Play Store Indonesia (2025–20 Desember 2026):** Shopee (`com.shopee.id`), Tokopedia (`com.tokopedia.tkpd`), Lazada (`com.lazada.android`), dan Blibli (`blibli.mobile.commerce`).
* **Ulasan Produk Tokopedia Indonesia:** `farhamu/tokopedia-product-reviews-2019` (Hugging Face Datasets, 40.607 ulasan produk).
