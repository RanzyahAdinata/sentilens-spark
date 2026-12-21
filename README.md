<div align="center">

# 💬⚡ SentiLens-Spark

### Analisis Sentimen & Pola Perilaku Pelanggan E-Commerce Indonesia (Update Desember 2026)
*Pipeline Big Data **Apache Spark**, **7 Model AI (Machine Learning & PyTorch Deep Learning)**, **K-Means Segmentasi Perilaku**, dan **Dashboard Live Real-Time***

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

[Tentang Proyek](#-1-tentang-proyek) •
[Contoh Output AI](#-2-contoh-nyata-cara-kerja-ai) •
[Temuan Utama](#-4-temuan-utama-sentimen--pola-perilaku-pelanggan) •
[Evaluasi 7 Model AI](#-5-evaluasi-7-model-ai--alasan-pemilihannya) •
[Kesimpulan](#-6-kesimpulan--rekomendasi-aksi-nyata) •
[Cara Menjalankan](#-7-struktur-proyek--cara-menjalankan)

</div>

---

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 1:** Analisis Sentimen Pelanggan (*Platform E-Commerce Indonesia: Shopee, Tokopedia, Lazada, Blibli*)

### ⚡ Ringkasan Cepat (30 Detik)

| 📦 Skala Data Asli (2026) | ⚡ Kecepatan Big Data | 🤖 Akurasi Model AI | 👥 Pola Perilaku Pelanggan |
| :---: | :---: | :---: | :---: |
| **160.607 Ulasan** | **12,57 Detik** | **87,55% Akurasi** | **4 Persona + 6 Aspek** |
| 4 e-commerce Indonesia<br>*(update s/d 20 Des 2026)* | Olah teks & normalisasi slang<br>di **Apache Spark (PySpark)** | **SentiLens Hybrid Ensemble**<br>*(Recall keluhan 89,69%)* | Segmentasi **K-Means AI**<br>per platform e-commerce |

---

## 🎯 1. Tentang Proyek

Setiap hari, empat platform e-commerce terbesar di Indonesia (**Shopee, Tokopedia, Lazada, dan Blibli**) menerima puluhan ribu ulasan pelanggan. Ulasan tersebut umumnya ditulis dalam bahasa sehari-hari yang penuh singkatan dan bahasa gaul—seperti *"apk lemot bgt"*, *"kurir lama nyasar"*, atau *"barang ori mantul"*—sehingga mustahil dibaca dan dipilah secara manual.

Melalui **SentiLens-Spark**, saya merancang sistem Big Data dan AI terpadu untuk mengubah ratusan ribu ulasan mentah menjadi **keputusan bisnis yang cepat, terukur, dan langsung bisa digunakan**:

1. **Pembersihan & Normalisasi Skala Besar (`Apache Spark`):** Mengolah **160.607 ulasan asli** dalam **12,57 detik**, menerjemahkan bahasa gaul Indonesia (*ga/gak → tidak, bgt → banget, apk → aplikasi*), membuang duplikat, dan menandai **6 aspek layanan**.
2. **Klasifikasi Sentimen + Pemetaan Perilaku Pelanggan:** Membandingkan **7 model klasifikasi sentimen** (*Supervised AI*) serta membangun **K-Means Clustering** (*Unsupervised AI*) untuk menemukan **4 tipe perilaku pelanggan** di tiap e-commerce.
3. **Aplikasi Demo *Real-Time* (`Streamlit`):** Siapa pun dapat langsung mengetik kalimat ulasan Bahasa Indonesia (atau mengunggah file CSV ulasan tokonya sendiri) dan langsung melihat **Sentimen, Aspek Keluhan, dan Rekomendasi Aksi Otomatis**.

---

## 🧪 2. Contoh Nyata Cara Kerja AI

Berikut gambaran langsung bagaimana **SentiLens-Spark** membaca ulasan mentah Bahasa Indonesia dan mengubahnya menjadi keputusan operasional:

| Ulasan Asli Pelanggan (Input) | Prediksi Sentimen | Aspek Terdeteksi | Rekomendasi Aksi Otomatis |
| :--- | :---: | :--- | :--- |
| *"Pengiriman cepat banget, barang ori sesuai foto, packing aman rapih!"* | 🟢 **Positif** *(99,2%)* | Produk & Kemasan, Pengiriman | Pertahankan standar penjual & kurir |
| *"Apk nya berat bgt habis update sering error, mau refund dana dipersulit!"* | 🔴 **Negatif** *(99,6%)* | Aplikasi & Teknis, Pembayaran & Refund | Eskalasi tiket bug ke tim developer & prioritas CS refund |
| *"Kurir lama banget nyasar terus, paket datang kardus penyok parah"* | 🔴 **Negatif** *(99,4%)* | Pengiriman & Kurir, Produk & Kemasan | Evaluasi SLA ekspedisi & standar pengemasan |

### 🏗️ Arsitektur Alur Sistem

```mermaid
flowchart LR
    A["1. Data Asli Indonesia\n160.607 Ulasan\nShopee · Tokopedia\nLazada · Blibli"] --> B["2. Apache Spark ETL\nCleaning, Slang ID,\nDeduplikasi & 6 Aspek"]
    B --> C["3. Pola Perilaku\nSpark SQL Analytics &\nK-Means 4 Persona"]
    B --> D["4. Latih 7 Model AI\nSpark MLlib, TF-IDF ML,\n& PyTorch Deep Learning"]
    D --> E["5. Hybrid Ensemble\n45% SVM + 35% LogReg\n+ 20% PyTorch (87,55%)"]
    C --> F["6. Streamlit Dashboard\nGrafik & Tes AI Live"]
    E --> F
```

---

## 📦 3. Sumber & Skala Data (Update Desember 2026)

Saya menggabungkan dua sumber data asli Bahasa Indonesia agar analisis mencakup pengalaman aplikasi terbaru sekaligus ulasan tingkat produk:

| Sumber Data | Cakupan Platform | Jumlah Baris | Rentang Waktu |
| :--- | :--- | ---: | :--- |
| **Google Play Store Indonesia (*Live*)** | Shopee, Tokopedia, Lazada, Blibli *(30.000/platform)* | 120.000 | 2022 – **20 Desember 2026** |
| **Tokopedia Product Reviews (Hugging Face)** | Ulasan produk (`farhamu/tokopedia-product-reviews-2019`) | 40.607 | Historis Produk |
| **Total Data Mentah** | **4 Platform E-Commerce Indonesia** | **160.607** | **57.748 ulasan di tahun 2026** |
| **Total Data Unik Bersih (Pasca Spark)** | Siap latih (`96.720` train · `23.889` test) | **120.609** | Bebas duplikat & teks kosong |

> [!NOTE]
> **Aturan Label Sentimen:** Rating **4–5** dikategorikan sebagai **Positif**, Rating **3** sebagai **Netral**, dan Rating **1–2** sebagai **Negatif**.

---

## 📊 4. Temuan Utama: Sentimen & Pola Perilaku Pelanggan

### 4.1 Perbandingan Kepuasan Pelanggan di 4 E-Commerce Indonesia

| Peringkat | Platform | Ulasan Bersih | Rata-rata Bintang | Positif (★ 4–5) | Netral (★ 3) | Negatif (★ 1–2) |
| :---: | :--- | ---: | :---: | ---: | ---: | ---: |
| 🥇 | **Tokopedia** | 57.679 | ★ **3.74** | **68.1%** | 5.5% | 26.4% |
| 🥈 | **Blibli** | 20.432 | ★ **3.69** | **65.7%** | 4.6% | 29.8% |
| 🥉 | **Shopee** | 21.231 | ★ 3.33 | 55.6% | 5.0% | 39.4% |
| 4 | **Lazada** | 21.267 | ★ 3.16 | 50.3% | 6.8% | **42.9%** |

<p align="center">
  <img src="reports/figures/01_platform_sentiment_comparison.png" alt="Perbandingan Sentimen 4 E-Commerce Indonesia" width="90%">
</p>

### 4.2 Apa yang Paling Dikeluhkan & Disukai Pembeli Indonesia? (6 Aspek Layanan)

| Aspek Layanan | Total Dibahas | Keluhan Negatif | % Negatif | % Positif | Inti Temuan |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 💳 **Pembayaran & Refund** | 11.409 | 7.901 | **69.3%** | 24.2% | Rasio kekecewaan **tertinggi** *(kendala refund, COD, paylater)* |
| 📱 **Aplikasi & Teknis** | 20.531 | **12.642** | **61.6%** | 31.9% | Volume keluhan **terbanyak #1** *(lemot, berat, bug pasca-update)* |
| 🎁 **Harga & Promo** | 17.442 | 7.394 | 42.4% | 51.5% | Keluhan soal biaya admin & syarat voucher gratis ongkir |
| 🚚 **Pengiriman & Kurir** | 30.882 | **12.621** | 40.9% | 52.5% | Volume keluhan **terbanyak #2** *(paket telat atau nyasar)* |
| 💬 **Layanan CS & Penjual** | 18.240 | 7.372 | 40.4% | 55.0% | Kecepatan respon admin/CS & penanganan komplain penjual |
| 📦 **Produk & Kemasan** | **43.777** | 9.255 | 21.1% | **73.9%** | Sumber **kepuasan terbesar** *(barang ori, sesuai, packing rapi)* |

<p align="center">
  <img src="reports/figures/02_six_aspect_complaints.png" alt="6 Aspek Keluhan Pembeli Indonesia" width="90%">
</p>

### 4.3 Identifikasi 4 Tipe Perilaku Pelanggan per E-Commerce (*K-Means AI*)

Selain memprediksi sentimen, saya menggunakan **K-Means Clustering** pada 120.609 ulasan bersih untuk memetakan **4 persona perilaku pelanggan** di tiap platform:

| Persona Perilaku (K-Means AI) | Porsi Total | Rata-rata Bintang | Panjang Ulasan | Dominan di Platform |
| :--- | :---: | :---: | :---: | :--- |
| 📦 **Pembeli Fokus Kualitas Produk** | 39.2% | ★ 4.02 | 6.5 kata | **Blibli (51.7%)**, Shopee (45.2%) |
| 😊 **Promoter Puas & Loyal** | 27.1% | ★ **4.39** | 10.6 kata | **Tokopedia (41.1%)** |
| 📱 **Pengeluh Teknis & Aplikasi** | 19.8% | ★ **1.70** | **27.0 kata** | **Lazada (26.1%)**, **Shopee (25.6%)** |
| 🚚 **Pengeluh Pengiriman & Layanan** | 13.9% | ★ 3.25 | 18.6 kata | **Lazada (17.5%)**, Blibli (15.3%) |

> [!IMPORTANT]
> **Pola Perilaku Menulis Universal:** Di seluruh 4 platform e-commerce Indonesia, **pembeli yang kecewa menulis 2,3× lebih panjang** (rata-rata **20–22 kata**) dibanding pembeli yang puas (**8–10 kata**). Semakin panjang sebuah ulasan baru masuk, semakin besar kemungkinan isinya berupa keluhan rinci yang butuh penanganan segera!

<p align="center">
  <img src="reports/figures/09_customer_behavior_segments_per_platform.png" alt="Segmentasi 4 Persona Perilaku Pelanggan per E-Commerce" width="90%">
</p>

---

## 🤖 5. Evaluasi 7 Model AI & Alasan Pemilihannya

Saya membandingkan **7 model AI** secara adil pada **23.889 ulasan uji Bahasa Indonesia** yang tidak pernah dilihat model saat pelatihan:

| Model AI | Alasan Saya Memilih Algoritma Ini | Akurasi ↑ | Weighted-F1 ↑ | Macro-F1 ↑ | Waktu Latih |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **🏆 SentiLens Hybrid Ensemble** | Menggabungkan 3 AI terbaik *(SVM 45% + LogReg 35% + PyTorch 20%)* agar prediksi lebih akurat dan stabil | **87.55%** | **85.39%** | 60.61% | 10.4 dtk |
| TF-IDF + LinearSVC (*Calibrated SVM*) | Sangat unggul memisahkan data teks berdimensi tinggi *(57.587 frasa 1–2 kata)* | 87.42% | 85.08% | 59.72% | 1.7 dtk |
| TF-IDF + Logistic Regression | Cepat, probabilistik, dan bobot kata/frasanya mudah dijelaskan ke orang awam | 87.37% | **85.40%** | 61.24% | 2.2 dtk |
| TF-IDF + Multinomial Naive Bayes | Baseline klasik super cepat sebagai pembanding awal | 87.20% | 84.92% | 59.28% | 0.01 dtk |
| PyTorch DeepNet (*Word-Embedding*) | **Deep Learning** dengan *class weighting* — paling peka mendeteksi kelas Netral | 85.43% | 85.19% | **65.11%** | 6.5 dtk |
| Apache Spark MLlib — Logistic Regression | Membuktikan pelatihan NLP berjalan **terdistribusi** langsung di Apache Spark | 84.46% | 82.66% | 59.59% | 4.9 dtk |
| Apache Spark MLlib — Naive Bayes | Baseline NLP probabilistik terdistribusi langsung di Spark MLlib | 81.65% | 82.80% | 63.67% | 0.9 dtk |

### Ketajaman Prediksi per Kelas Sentimen (*SentiLens Hybrid Ensemble*)

| Kelas Sentimen | Data Uji | Precision | Recall | F1-Score | Penjelasan Sederhana |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 🟢 **Positif (★ 4–5)** | 14.869 | **90.88%** | **93.92%** | **92.37%** | Sangat akurat mengenali ulasan kepuasan pelanggan |
| 🔴 **Negatif (★ 1–2)** | 7.719 | **82.04%** | **89.69%** | **85.69%** | Hampir **9 dari 10 keluhan** berhasil tertangkap otomatis |
| 🟡 **Netral (★ 3)** | 1.301 *(5,4%)* | 31.33% | 2.00% | 3.76% | Paling sulit karena data timpang & isinya sering campuran pujian + keluhan |

> [!TIP]
> **Cara Membaca Metrik untuk Orang Awam:**
> * **Akurasi (87,55%):** Dari 100 ulasan baru, hampir 88 ulasan berhasil ditebak sentimennya dengan benar.
> * **Recall Negatif (89,69%):** Dari 100 pelanggan yang marah/komplain, hampir 90 orang langsung berhasil dideteksi AI tanpa terlewat.
> * **Catatan Pengembangan:** Untuk meningkatkan akurasi kelas **Netral** dan sarkasme halus di lingkungan produksi, model dapat ditingkatkan menggunakan *fine-tuning* **IndoBERT** pada GPU.

<p align="center">
  <img src="reports/figures/06_model_comparison_benchmark.png" alt="Perbandingan 7 Model AI" width="90%">
</p>

<details>
<summary><b>🖼️ Klik untuk melihat grafik tambahan (Peta Panas Keluhan, Tren 2026, & Confusion Matrix)</b></summary>
<br>
<p align="center"><img src="reports/figures/03_aspect_platform_heatmap.png" alt="Peta Panas Keluhan" width="85%"></p>
<p align="center"><img src="reports/figures/04_monthly_sentiment_trend_2026.png" alt="Tren Bulanan 2026" width="85%"></p>
<p align="center"><img src="reports/figures/07_confusion_matrix_and_dl_curve.png" alt="Confusion Matrix & PyTorch Curve" width="85%"></p>
</details>

---

## ✅ 6. Kesimpulan & Rekomendasi Aksi Nyata

1. **Solusi Terbukti Akurat & Cepat di Skala Big Data:** Melalui kombinasi **Apache Spark** (olah **160.607 ulasan** dalam **12,57 detik**) dan **SentiLens Hybrid Ensemble** (**akurasi 87,55%**, **Recall keluhan 89,69%**), saya berhasil membangun sistem yang mengubah ulasan berbahasa gaul Indonesia menjadi wawasan bisnis secara otomatis.
2. **Rekomendasi Spesifik per Platform Berdasarkan Data Nyata 2026:**

| Platform | Kekuatan Utama | Masalah Paling Mendesak | Rekomendasi Aksi Prioritas |
| :--- | :--- | :--- | :--- |
| **Tokopedia** | Dominan *Promoter Loyal* (**41,1%**) | Aplikasi & Teknis (**72,0%** neg), Refund (**77,3%** neg) | Fokus stabilitas aplikasi pasca-update & transparansi proses refund |
| **Shopee** | Basis pembeli produk besar (**45,2%**) | Pengiriman/Kurir (**57,7%** neg), Refund (**62,7%** neg) | Evaluasi SLA ekspedisi & percepatan klaim COD/pengembalian dana |
| **Lazada** | Kepuasan produk cukup baik | Keluhan global tertinggi (**42,9%**), Refund (**68,7%** neg) | Perbaikan menyeluruh performa aplikasi & alur penyelesaian komplain |
| **Blibli** | Fokus kualitas produk tertinggi (**51,7%**) | Refund (**61,8%** neg), Layanan CS (**54,1%** neg) | Percepat respon CS & pertahankan keunggulan kurasi produk ori |

3. **Siap Diterapkan di Industri E-Commerce:** Sistem ini dapat langsung diintegrasikan untuk **Auto-Ticket Routing CS** (keluhan *refund/penipuan* langsung masuk antrean prioritas), **Early Warning Bug Aplikasi** setelah rilis versi baru, serta **audit performa kurir dan penjual secara *real-time***.

---

## 🚀 7. Struktur Proyek & Cara Menjalankan

### Prasyarat & Instalasi Singkat
* **Python 3.10–3.12** *(disarankan 3.12)* & **Java 17 (OpenJDK 17)** untuk Apache Spark 3.5 *(macOS: `brew install openjdk@17` · Ubuntu: `sudo apt install openjdk-17-jdk`)*.

```bash
git clone https://github.com/RanzyahAdinata/sentilens-spark.git
cd sentilens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### ⚡ Cara Tercepat: Langsung Jalankan Dashboard + Tes AI Real-Time
> Seluruh hasil analitik Spark SQL dan model prediksi *real-time* (`models_artifacts/sentilens_live_pipeline.joblib`) sudah saya sertakan di repositori, sehingga dashboard dan fitur ketik ulasan langsung bisa dicoba tanpa menunggu training ulang:
```bash
streamlit run dashboard/app.py
```

### 🔄 Menjalankan Ulang Seluruh Pipeline Big Data & AI dari Nol
```bash
python scripts/run_all.py
```

<details>
<summary><b>📁 Klik untuk melihat Struktur Folder Proyek & Perintah Per-Tahap</b></summary>

```text
sentilens-spark/
├── dashboard/
│   └── app.py                               # Dashboard Streamlit 5 halaman + Tes AI Live & Upload CSV
├── models_artifacts/
│   └── sentilens_live_pipeline.joblib       # Model siap pakai (5,69 MB) untuk prediksi real-time
├── notebooks/
│   └── 01_sentilens_end_to_end_analysis.ipynb  # Notebook analisis lengkap dengan seluruh output & grafik
├── reports/
│   ├── figures/                             # 9 grafik resolusi tinggi (200 DPI PNG) untuk laporan
│   └── metrics/                             # Audit JSON, evaluasi 7 model, per-kelas, & tabel Spark SQL
├── scripts/
│   ├── download_data.py                     # Unduh 160k+ ulasan asli Indonesia (Play Store Live + HF)
│   └── run_all.py                           # Orchestrator menjalankan seluruh pipeline end-to-end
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

**Menjalankan per tahap secara modular:**
```bash
python scripts/download_data.py                    # 1. Unduh 160k+ ulasan terbaru Indonesia
python src/etl/spark_pipeline.py                   # 2. Olah Big Data & 6 aspek di Apache Spark
python src/models/customer_behavior_clustering.py  # 3. Segmentasi 4 persona perilaku (K-Means)
python src/models/train_spark_mllib.py             # 4. Latih model terdistribusi Spark MLlib
python src/models/train_ml_dl.py                   # 5. Latih TF-IDF ML, PyTorch, & Hybrid Ensemble
python src/visualization/generate_charts.py        # 6. Buat 9 grafik ke reports/figures/
```
</details>

---

## 📄 Sumber Dataset
* **Google Play Store Indonesia (*Live*, 2025–20 Desember 2026):** Shopee (`com.shopee.id`), Tokopedia (`com.tokopedia.tkpd`), Lazada (`com.lazada.android`), dan Blibli (`blibli.mobile.commerce`).
* **Tokopedia Product Reviews (Hugging Face):** `farhamu/tokopedia-product-reviews-2019` (40.607 ulasan produk).
