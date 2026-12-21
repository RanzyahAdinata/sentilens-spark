# SentiLens-Spark 💬⚡

**Analisis Sentimen & Pola Perilaku Pelanggan E-Commerce Indonesia (Shopee, Tokopedia, Lazada, Blibli — Update Desember 2026) Menggunakan Apache Spark, Machine Learning, dan PyTorch Deep Learning**

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20AI%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 1:** Analisis Sentimen Pelanggan (*E-Commerce Indonesia*)  
> **Cakupan Data:** **160.607 ulasan asli Bahasa Indonesia** dari **Shopee, Tokopedia, Lazada, dan Blibli** (termasuk **57.748 ulasan terbaru tahun 2026 hingga 20 Desember 2026**).

### 📑 Daftar Isi
1. [Tentang Proyek](#1-tentang-proyek)
2. [Cara Kerja Sistem](#2-cara-kerja-sistem)
3. [Data yang Digunakan](#3-data-yang-digunakan)
4. [Temuan Utama: Sentimen & Pola Perilaku Pelanggan](#4-temuan-utama-sentimen--pola-perilaku-pelanggan)
5. [Perbandingan 7 Model AI & Alasan Pemilihannya](#5-perbandingan-7-model-ai--alasan-pemilihannya)
6. [Kesimpulan & Rekomendasi Aksi Nyata](#6-kesimpulan--rekomendasi-aksi-nyata)
7. [Struktur Proyek & Cara Menjalankan](#7-struktur-proyek--cara-menjalankan)

---

## 1. Tentang Proyek

Setiap hari, empat platform e-commerce terbesar di Indonesia (**Shopee, Tokopedia, Lazada, dan Blibli**) menerima puluhan ribu ulasan dari pelanggan. Ulasan tersebut ditulis dalam bahasa sehari-hari yang penuh singkatan dan bahasa gaul—seperti *"apk lemot bgt"*, *"kurir lama nyasar"*, atau *"barang ori mantul"*—sehingga mustahil dibaca dan dikelompokkan secara manual.

Melalui **SentiLens-Spark**, saya membangun sistem Big Data dan AI terpadu untuk mengubah ratusan ribu ulasan mentah menjadi wawasan bisnis yang langsung bisa ditindaklanjuti:

* **Olah Data Besar dengan Apache Spark (`PySpark`):** Membersihkan **160.607 ulasan** dalam **12,57 detik**, menormalkan bahasa gaul Indonesia, dan menandai **6 aspek layanan** (*Aplikasi & Teknis, Pengiriman & Kurir, Produk & Kemasan, Pembayaran & Refund, Harga & Promo, Layanan CS & Penjual*).
* **Prediksi Sentimen & Pemetaan Perilaku Pelanggan:** Menggabungkan **7 model klasifikasi sentimen** (*Supervised AI*, akurasi hingga **87,55%**) dengan **K-Means Clustering** (*Unsupervised AI*) untuk mengelompokkan **4 tipe/persona pelanggan** pada masing-masing e-commerce.
* **Aplikasi Siap Pakai (*Live Demo*):** Menyediakan **Dashboard Streamlit Interaktif** di mana siapa pun bisa langsung mengetik kalimat ulasan Bahasa Indonesia (atau mengunggah file CSV ulasan tokonya sendiri) dan seketika melihat hasil **Sentimen + Aspek Keluhan + Rekomendasi Aksi**.

---

## 2. Cara Kerja Sistem

```mermaid
flowchart LR
    A["1. Pengumpulan Data\n160.607 Ulasan Asli Indonesia\n(Shopee, Tokopedia, Lazada, Blibli)"] --> B["2. Olah Big Data (Apache Spark)\nBersihkan Teks, Normalisasi Slang,\n& Deteksi 6 Aspek Layanan"]
    B --> C["3. Pemetaan Perilaku\nSpark SQL Analytics &\nK-Means 4 Persona Pelanggan"]
    B --> D["4. Pelatihan 7 Model AI\nSpark MLlib, TF-IDF ML,\n& PyTorch Deep Learning"]
    D --> E["5. Model Terbaik\nSentiLens Hybrid Ensemble\n(Akurasi 87,55%)"]
    C --> F["6. Dashboard Interaktif\nVisualisasi & Tes AI Real-Time"]
    E --> F
```

---

## 3. Data yang Digunakan

Saya menggabungkan dua sumber data asli Bahasa Indonesia agar analisis mencakup pengalaman aplikasi terbaru sekaligus ulasan produk:

| Sumber Data | Cakupan | Jumlah Ulasan | Periode Data |
| :--- | :--- | ---: | :--- |
| **Google Play Store Indonesia (*Live*)** | Shopee, Tokopedia, Lazada, Blibli (30.000/platform) | 120.000 | 2022 – **20 Desember 2026** |
| **Ulasan Produk Tokopedia (Hugging Face)** | Ulasan produk lintas kategori (`farhamu/tokopedia-product-reviews-2019`) | 40.607 | Historis Produk |
| **Total Data Mentah** | **4 Platform E-Commerce Indonesia** | **160.607** | **57.748 ulasan di tahun 2026** |
| **Total Data Unik Bersih (Pasca Spark)** | Siap latih (`96.720` train · `23.889` test) | **120.609** | Bebas duplikat & teks kosong |

**Pemetaan Label Sentimen:** Rating 4–5 = **Positif**, Rating 3 = **Netral**, Rating 1–2 = **Negatif**.

---

## 4. Temuan Utama: Sentimen & Pola Perilaku Pelanggan

### 4.1 Perbandingan Kepuasan Pelanggan di 4 E-Commerce Indonesia

| Platform | Ulasan Bersih | Rata-rata Bintang | Positif (★ 4–5) | Netral (★ 3) | Negatif (★ 1–2) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **Tokopedia** | 57.679 | ★ **3.74** | **68.1%** | 5.5% | 26.4% |
| **Blibli** | 20.432 | ★ **3.69** | **65.7%** | 4.6% | 29.8% |
| **Shopee** | 21.231 | ★ 3.33 | 55.6% | 5.0% | 39.4% |
| **Lazada** | 21.267 | ★ 3.16 | 50.3% | 6.8% | **42.9%** |

<p align="center">
  <img src="reports/figures/01_platform_sentiment_comparison.png" alt="Perbandingan Sentimen 4 E-Commerce Indonesia" width="90%">
</p>

### 4.2 Apa yang Paling Dikeluhkan & Disukai Pembeli Indonesia?

| Aspek Layanan | Total Dibahas | Jumlah Keluhan | % Negatif | % Positif | Ringkasan Temuan |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Pembayaran & Refund** | 11.409 | 7.901 | **69.3%** | 24.2% | Rasio kekecewaan **paling tinggi** (kendala refund, COD, paylater) |
| **Aplikasi & Teknis** | 20.531 | **12.642** | **61.6%** | 31.9% | Jumlah keluhan **terbanyak #1** (lemot, berat, bug pasca-update) |
| **Harga & Promo** | 17.442 | 7.394 | 42.4% | 51.5% | Sorotan pada biaya admin dan ketentuan voucher gratis ongkir |
| **Pengiriman & Kurir** | 30.882 | **12.621** | 40.9% | 52.5% | Jumlah keluhan **terbanyak #2** (paket telat atau salah alamat) |
| **Layanan CS & Penjual** | 18.240 | 7.372 | 40.4% | 55.0% | Kecepatan respon CS dan penanganan komplain penjual |
| **Produk & Kemasan** | **43.777** | 9.255 | 21.1% | **73.9%** | Sumber **kepuasan terbesar** (barang sesuai, ori, kemasan rapi) |

<p align="center">
  <img src="reports/figures/02_six_aspect_complaints.png" alt="6 Aspek Keluhan Pembeli Indonesia" width="90%">
</p>

### 4.3 Identifikasi 4 Tipe Perilaku Pelanggan per E-Commerce (*K-Means AI*)

Selain membaca sentimen, saya menggunakan **K-Means Clustering** untuk memetakan pola perilaku pelanggan di setiap platform:

| Tipe / Persona Pelanggan | Porsi Total | Rata-rata Bintang | Panjang Ulasan | Paling Dominan di Platform |
| :--- | :---: | :---: | :---: | :--- |
| **📦 Pembeli Fokus Kualitas Produk** | 39.2% | ★ 4.02 | 6.5 kata | **Blibli (51.7%)**, Shopee (45.2%) |
| **😊 Promoter Puas & Loyal** | 27.1% | ★ **4.39** | 10.6 kata | **Tokopedia (41.1%)** |
| **📱 Pengeluh Teknis & Aplikasi** | 19.8% | ★ **1.70** | **27.0 kata** | **Lazada (26.1%)**, **Shopee (25.6%)** |
| **🚚 Pengeluh Pengiriman & Layanan** | 13.9% | ★ 3.25 | 18.6 kata | **Lazada (17.5%)**, Blibli (15.3%) |

> **Pola Perilaku Penting:** Di seluruh empat e-commerce Indonesia, **pelanggan yang kecewa menulis 2,3× lebih panjang** (rata-rata **20–22 kata**) dibandingkan pelanggan yang puas (**8–10 kata**).

<p align="center">
  <img src="reports/figures/09_customer_behavior_segments_per_platform.png" alt="Segmentasi 4 Persona Perilaku Pelanggan per E-Commerce" width="90%">
</p>

---

## 5. Perbandingan 7 Model AI & Alasan Pemilihannya

Saya menguji **7 model AI** pada **23.889 ulasan uji Bahasa Indonesia** yang belum pernah dilihat model saat pelatihan:

| Model AI | Alasan Pemilihan | Akurasi ↑ | Weighted-F1 ↑ | Macro-F1 ↑ | Waktu Latih |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **🏆 SentiLens Hybrid Ensemble** | Menggabungkan 3 model terbaik (*SVM 45% + LogReg 35% + PyTorch 20%*) agar prediksi lebih stabil dan akurat | **87.55%** | **85.39%** | 60.61% | 10.4 dtk |
| TF-IDF + LinearSVC (*Calibrated SVM*) | Sangat kuat memisahkan data teks berdimensi tinggi (57.587 frasa 1–2 kata) | 87.42% | 85.08% | 59.72% | 1.7 dtk |
| TF-IDF + Logistic Regression | Cepat, probabilistik, dan bobot katanya mudah dijelaskan kepada orang non-teknis | 87.37% | **85.40%** | 61.24% | 2.2 dtk |
| TF-IDF + Multinomial Naive Bayes | Baseline klasik yang super cepat sebagai pembanding awal | 87.20% | 84.92% | 59.28% | 0.01 dtk |
| PyTorch DeepNet (*Word-Embedding*) | Model **Deep Learning** dengan *class weighting* — paling baik mengenali kelas Netral | 85.43% | 85.19% | **65.11%** | 6.5 dtk |
| Apache Spark MLlib — Logistic Regression | Membuktikan pelatihan NLP berjalan **terdistribusi** langsung di mesin Big Data Spark | 84.46% | 82.66% | 59.59% | 4.9 dtk |
| Apache Spark MLlib — Naive Bayes | Baseline probabilistik terdistribusi langsung di Spark MLlib | 81.65% | 82.80% | 63.67% | 0.9 dtk |

### Ketajaman Prediksi per Kelas Sentimen (*SentiLens Hybrid Ensemble*)

| Kelas Sentimen | Jumlah Data Uji | Precision | Recall | F1-Score | Arti Praktisnya |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Positif (★ 4–5)** | 14.869 | **90.88%** | **93.92%** | **92.37%** | Sangat akurat mengenali ulasan kepuasan pelanggan |
| **Negatif (★ 1–2)** | 7.719 | **82.04%** | **89.69%** | **85.69%** | Hampir **9 dari 10 keluhan** berhasil tertangkap otomatis |
| **Netral (★ 3)** | 1.301 *(5,4%)* | 31.33% | 2.00% | 3.76% | Paling sulit karena porsi datanya kecil & isinya sering campuran pujian + keluhan |

> **Catatan Kritis:** Ketimpangan kelas Netral berhasil ditekan pada **PyTorch DeepNet** (*Macro-F1* **65,11%**). Untuk pengembangan lanjutan di skala produksi, akurasi kelas Netral dan kalimat sarkasme dapat ditingkatkan lebih jauh menggunakan *fine-tuning* **IndoBERT** pada GPU.

<p align="center">
  <img src="reports/figures/06_model_comparison_benchmark.png" alt="Perbandingan 7 Model AI" width="90%">
</p>

---

## 6. Kesimpulan & Rekomendasi Aksi Nyata

Berdasarkan seluruh hasil analisis Big Data dan pemodelan AI yang saya lakukan, kesimpulan utamanya adalah:

1. **Solusi Terbukti Efektif & Akurat:** Penggabungan **Apache Spark** (olah 160.607 ulasan dalam 12,57 detik) dan **SentiLens Hybrid Ensemble** menghasilkan akurasi **87,55%** dengan tingkat penangkapan keluhan negatif (**Recall**) sebesar **89,69%**.
2. **Prioritas Perbaikan Spesifik per Platform (Data 2026):**
   * **Tokopedia:** Pertahankan dominasi *Promoter Loyal* (**41,1%**), namun segera perbaiki stabilitas **Aplikasi & Teknis (72,0% negatif)** serta proses **Pembayaran & Refund (77,3% negatif)**.
   * **Shopee:** Evaluasi ketepatan waktu **Pengiriman & Kurir (57,7% negatif)** serta percepat penyelesaian **Pembayaran & Refund (62,7% negatif)**.
   * **Lazada:** Membutuhkan perbaikan paling mendesak karena tingkat keluhan global tertinggi (**42,9%**), terutama pada **Pembayaran & Refund (68,7% negatif)** dan **Aplikasi & Teknis (67,1% negatif)**.
   * **Blibli:** Pertahankan reputasi **Kualitas Produk (65,7% positif)** sambil tingkatkan kecepatan **Layanan CS (54,1% negatif)** dan **Refund (61,8% negatif)**.
3. **Penerapan Langsung di Dunia Nyata:** Sistem ini dapat langsung dipakai tim e-commerce untuk **Auto-Ticket Routing CS** (meneruskan komplain *refund/penipuan* ke antrean prioritas dalam hitungan detik), **Early Warning Bug Aplikasi** pasca-update, dan **audit otomatis kurir serta penjual**.

---

## 7. Struktur Proyek & Cara Menjalankan

### Struktur Direktori
```text
sentilens-spark/
├── dashboard/
│   └── app.py                               # Dashboard Streamlit 5 halaman + Tes AI Real-Time & Upload CSV
├── models_artifacts/
│   └── sentilens_live_pipeline.joblib       # Model siap pakai (5,69 MB) untuk prediksi real-time
├── notebooks/
│   └── 01_sentilens_end_to_end_analysis.ipynb  # Notebook analisis lengkap dengan output tabel & grafik
├── reports/
│   ├── figures/                             # 9 grafik resolusi tinggi (200 DPI PNG) untuk laporan
│   └── metrics/                             # Hasil audit JSON, evaluasi 7 model, & tabel analitik Spark SQL
├── scripts/
│   ├── download_data.py                     # Unduh 160k+ ulasan asli Indonesia (Play Store Live + HF)
│   └── run_all.py                           # Jalankan seluruh pipeline dari awal sampai akhir
├── src/
│   ├── config.py                            # Konfigurasi path, kamus slang Indonesia, & 6 aspek layanan
│   ├── etl/
│   │   ├── text_cleaner.py                  # Pembersih teks Bahasa Indonesia & detektor 6 aspek
│   │   └── spark_pipeline.py                # Apache Spark ETL, normalisasi slang, & query Spark SQL
│   ├── models/
│   │   ├── metrics.py                       # Perhitungan Accuracy, Weighted-F1, Macro-F1, & Confusion Matrix
│   │   ├── customer_behavior_clustering.py  # K-Means segmentasi 4 persona perilaku pelanggan per platform
│   │   ├── train_spark_mllib.py             # Pelatihan NLP terdistribusi di Apache Spark MLlib
│   │   └── train_ml_dl.py                   # TF-IDF ML, PyTorch DeepNet, Hybrid Ensemble, & Live Predictor
│   └── visualization/
│       └── generate_charts.py               # Generator 9 grafik Bahasa Indonesia
├── requirements.txt
└── README.md
```

### Prasyarat & Instalasi
* **Python 3.10–3.12** (disarankan 3.12)
* **Java 17 (OpenJDK 17)** untuk Apache Spark 3.5 *(macOS: `brew install openjdk@17` · Ubuntu: `sudo apt install openjdk-17-jdk`)*

```bash
git clone https://github.com/RanzyahAdinata/sentilens-spark.git
cd sentilens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Cara Cepat Menjalankan Dashboard & Demo Live AI
> Seluruh hasil analitik Spark SQL dan model prediksi *real-time* sudah disertakan di repositori, sehingga dashboard bisa langsung dijalankan tanpa menunggu training ulang:
```bash
streamlit run dashboard/app.py
```

### Menjalankan Ulang Seluruh Pipeline dari Awal
```bash
python scripts/run_all.py
```
Atau jalankan secara bertahap:
```bash
python scripts/download_data.py                    # 1. Unduh 160k+ ulasan terbaru Indonesia
python src/etl/spark_pipeline.py                   # 2. Olah Big Data & 6 aspek di Apache Spark
python src/models/customer_behavior_clustering.py  # 3. Segmentasi 4 persona perilaku (K-Means)
python src/models/train_spark_mllib.py             # 4. Latih model terdistribusi Spark MLlib
python src/models/train_ml_dl.py                   # 5. Latih TF-IDF ML, PyTorch, & Hybrid Ensemble
python src/visualization/generate_charts.py        # 6. Buat 9 grafik ke reports/figures/
```

---

## 📄 Sumber Dataset
* **Google Play Store Indonesia (*Live*, 2025–20 Desember 2026):** Shopee (`com.shopee.id`), Tokopedia (`com.tokopedia.tkpd`), Lazada (`com.lazada.android`), dan Blibli (`blibli.mobile.commerce`).
* **Tokopedia Product Reviews (Hugging Face):** `farhamu/tokopedia-product-reviews-2019` (40.607 ulasan produk).
