<div align="center">

# 💬⚡ SentiLens-Spark

### Analisis Sentimen & Pola Perilaku Pelanggan E-Commerce Indonesia (Update Desember 2026)
*Mengubah **160.607 ulasan asli pembeli Shopee, Tokopedia, Lazada, dan Blibli** menjadi jawaban jelas: apa yang pelanggan sukai, apa yang paling mereka keluhkan, dan perbaikan apa yang harus dilakukan.*

[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.3-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

[Masalah & Solusi](#-1-masalah-apa-yang-diselesaikan-program-ini) •
[Contoh Hasil AI](#-2-contoh-nyata-hasil-kerja-program) •
[Temuan Data 2026](#-4-temuan-utama-apa-kata-pembeli-indonesia) •
[Akurasi Model AI](#-5-seberapa-pintar-model-ai-yang-saya-bangun) •
[Kesimpulan](#-6-kesimpulan--rekomendasi-aksi-nyata) •
[Cara Menjalankan](#-7-cara-menjalankan-proyek)

</div>

---

> **Tugas Besar Mata Kuliah:** Artificial Intelligence dan Big Data  
> **Studi Kasus 1:** Analisis Sentimen Pelanggan (*Platform E-Commerce Indonesia: Shopee, Tokopedia, Lazada, Blibli*)

---

## 🎯 1. Masalah Apa yang Diselesaikan Program Ini?

* **Masalah di Dunia Nyata:** Setiap hari, **Shopee, Tokopedia, Lazada, dan Blibli** menerima puluhan ribu ulasan dari pembeli Indonesia. Ulasan itu ditulis pakai bahasa sehari-hari yang penuh singkatan dan bahasa gaul—seperti *"apk lemot bgt"*, *"kurir lama nyasar"*, atau *"barang ori mantul"*. Mustahil tim perusahaan membaca semuanya satu per satu secara manual.
* **Solusi yang Saya Bangun (`SentiLens-Spark`):** Saya membuat sistem berbasis **Apache Spark** (mesin pengolah data besar) dan **AI** yang mampu:
  1. **Membaca & membersihkan 160.607 ulasan asli hanya dalam 12,57 detik**, termasuk menerjemahkan bahasa gaul Indonesia (*gak → tidak, bgt → banget, apk → aplikasi*).
  2. **Menebak perasaan pelanggan otomatis** (*Positif / Netral / Negatif*) dengan tingkat ketepatan **87,55%**.
  3. **Menemukan akar keluhan & tipe perilaku pelanggan** di masing-masing e-commerce—sehingga perusahaan tahu persis bagian mana yang harus diperbaiki lebih dulu.
* **Hasil yang Langsung Bisa Dipakai:** Saya juga membuat **Dashboard Interaktif** di mana siapa pun bisa **langsung mengetik kalimat ulasan Bahasa Indonesia** (atau mengunggah file CSV ulasan tokonya sendiri) dan langsung mendapatkan analisis sentimen beserta saran tindakannya.

---

## 🧪 2. Contoh Nyata Hasil Kerja Program

Begitu sebuah ulasan pelanggan masuk, inilah yang langsung dihasilkan oleh **SentiLens-Spark**:

| Contoh Ulasan Asli Pembeli | Tebakan AI | Topik yang Dibahas | Saran Tindakan Otomatis |
| :--- | :---: | :--- | :--- |
| *"Pengiriman cepat banget, barang ori sesuai foto, packing aman rapih!"* | 🟢 **Positif** *(99,2% yakin)* | Produk & Kemasan, Pengiriman | Pertahankan kualitas penjual & kurir |
| *"Apk nya berat bgt habis update sering error, mau refund dana dipersulit!"* | 🔴 **Negatif** *(99,6% yakin)* | Aplikasi & Teknis, Pembayaran & Refund | Teruskan laporan bug ke tim IT & prioritaskan CS refund |
| *"Kurir lama banget nyasar terus, paket datang kardus penyok parah"* | 🔴 **Negatif** *(99,4% yakin)* | Pengiriman & Kurir, Produk & Kemasan | Tegur/evaluasi ekspedisi & perbaiki standar pengemasan |

### 🏗️ Alur Kerja Program dari Awal sampai Akhir

```mermaid
flowchart LR
    A["1. Kumpulkan Data\n160.607 Ulasan Asli\nShopee · Tokopedia\nLazada · Blibli"] --> B["2. Olah di Apache Spark\nHapus simbol, ubah bahasa gaul,\n& deteksi 6 topik keluhan"]
    B --> C["3. Petakan Perilaku\nBandingkan 4 platform &\nkelompokkan 4 tipe pembeli"]
    B --> D["4. Latih 7 Model AI\nSpark MLlib, Machine Learning,\n& PyTorch Deep Learning"]
    D --> E["5. Gabungkan AI Terbaik\nSentiLens Hybrid Ensemble\n(Akurasi 87,55%)"]
    C --> F["6. Tampilkan di Dashboard\nGrafik Jelas & Tes AI Live"]
    E --> F
```

---

## 📦 3. Data yang Saya Gunakan (Update Desember 2026)

Saya menggabungkan dua sumber data asli Bahasa Indonesia agar hasilnya mencakup pengalaman aplikasi terbaru sekaligus ulasan produk:

| Sumber Data | Platform | Jumlah Data | Periode Waktu |
| :--- | :--- | ---: | :--- |
| **Ulasan Live Google Play Store Indonesia** | Shopee, Tokopedia, Lazada, Blibli *(30.000/platform)* | 120.000 | 2022 – **20 Desember 2026** |
| **Ulasan Produk Tokopedia (Hugging Face)** | Tokopedia (`farhamu/tokopedia-product-reviews-2019`) | 40.607 | Historis Produk |
| **Total Data Mentah** | **4 E-Commerce Terbesar Indonesia** | **160.607** | **57.748 ulasan di tahun 2026** |
| **Data Unik Bersih (Siap Dianalisis AI)** | Dibagi `96.720` data latih & `23.889` data uji | **120.609** | Sudah bebas duplikat & spam |

> [!NOTE]
> **Cara Pelabelan Sederhana:** Bintang **4–5** = **Positif (Puas)** · Bintang **3** = **Netral (Biasa/Campuran)** · Bintang **1–2** = **Negatif (Kecewa)**.

---

## 📊 4. Temuan Utama: Apa Kata Pembeli Indonesia?

### 4.1 Platform Mana yang Pelanggannya Paling Puas?

| Peringkat | Platform | Jumlah Ulasan Bersih | Rata-rata Bintang | Puas / Positif | Netral | Kecewa / Negatif |
| :---: | :--- | ---: | :---: | ---: | ---: | ---: |
| 🥇 | **Tokopedia** | 57.679 | ★ **3.74** | **68,1%** | 5,5% | 26,4% |
| 🥈 | **Blibli** | 20.432 | ★ **3.69** | **65,7%** | 4,6% | 29,8% |
| 🥉 | **Shopee** | 21.231 | ★ 3.33 | 55,6% | 5,0% | 39,4% |
| 4 | **Lazada** | 21.267 | ★ 3.16 | 50,3% | 6,8% | **42,9%** |

> **Intinya:** **Tokopedia (68,1% puas)** dan **Blibli (65,7% puas)** unggul dalam kepuasan pelanggan, sedangkan **Lazada (42,9% kecewa)** dan **Shopee (39,4% kecewa)** menerima porsi keluhan lebih besar.

<p align="center">
  <img src="reports/figures/01_platform_sentiment_comparison.png" alt="Perbandingan Sentimen 4 E-Commerce Indonesia" width="90%">
</p>

### 4.2 Masalah Apa yang Paling Sering Membuat Pembeli Marah?

Saya mengelompokkan seluruh ulasan ke dalam **6 topik layanan nyata**:

| Topik Layanan | Total Dibahas | Jumlah Keluhan | % Kecewa | % Puas | Arti bagi Bisnis |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 💳 **Pembayaran & Refund** | 11.409 | 7.901 | **69,3%** | 24,2% | **Paling bikin marah** *(uang refund lambat, masalah COD/paylater)* |
| 📱 **Aplikasi & Teknis** | 20.531 | **12.642** | **61,6%** | 31,9% | **Keluhan terbanyak #1** *(aplikasi lemot, berat, error setelah update)* |
| 🎁 **Harga & Promo** | 17.442 | 7.394 | 42,4% | 51,5% | Protes biaya admin & syarat voucher gratis ongkir |
| 🚚 **Pengiriman & Kurir** | 30.882 | **12.621** | 40,9% | 52,5% | **Keluhan terbanyak #2** *(paket terlambat atau kurir salah alamat)* |
| 💬 **Layanan CS & Penjual** | 18.240 | 7.372 | 40,4% | 55,0% | CS lambat merespon atau komplain kurang dibantu |
| 📦 **Produk & Kemasan** | **43.777** | 9.255 | 21,1% | **73,9%** | **Paling bikin puas** *(barang ori, sesuai foto, kemasan rapi)* |

> **Intinya:** Pembeli Indonesia sebenarnya **puas dengan barang yang diterima (73,9% positif)**. Kekecewaan terbesar justru datang dari **urusan pengembalian dana/refund (69,3% negatif)**, **aplikasi yang lemot/error (61,6% negatif)**, dan **kurir/pengiriman**.

<p align="center">
  <img src="reports/figures/02_six_aspect_complaints.png" alt="6 Aspek Keluhan Pembeli Indonesia" width="90%">
</p>

### 4.3 Seperti Apa Pola Perilaku Pembeli di Tiap E-Commerce? (*K-Means AI*)

Dengan algoritma pengelompokan otomatis (**K-Means Clustering**), saya menemukan **4 tipe/karakter pembeli** yang berbeda di tiap platform:

| Tipe Pembeli (Hasil AI) | Porsi Total | Rata-rata Bintang | Panjang Teks | Paling Banyak Ditemukan di |
| :--- | :---: | :---: | :---: | :--- |
| 📦 **Pembeli Fokus Kualitas Produk** | 39,2% | ★ 4.02 | 6,5 kata *(singkat)* | **Blibli (51,7%)**, Shopee (45,2%) |
| 😊 **Promoter Puas & Loyal** | 27,1% | ★ **4.39** | 10,6 kata | **Tokopedia (41,1%)** |
| 📱 **Pengeluh Teknis & Aplikasi** | 19,8% | ★ **1.70** | **27,0 kata *(sangat panjang)*** | **Lazada (26,1%)**, **Shopee (25,6%)** |
| 🚚 **Pengeluh Pengiriman & Layanan** | 13,9% | ★ 3.25 | 18,6 kata | **Lazada (17,5%)**, Blibli (15,3%) |

> [!IMPORTANT]
> **Pola Perilaku Paling Menarik:** Di keempat e-commerce Indonesia, **pembeli yang kecewa selalu menulis 2,3× lebih panjang** (rata-rata **20–22 kata**) dibanding pembeli yang puas (hanya **8–10 kata**). Artinya, begitu masuk ulasan panjang, sistem CS bisa langsung curiga itu adalah keluhan rinci yang butuh penanganan cepat!

<p align="center">
  <img src="reports/figures/09_customer_behavior_segments_per_platform.png" alt="Segmentasi 4 Persona Perilaku Pelanggan per E-Commerce" width="90%">
</p>

---

## 🤖 5. Seberapa Pintar Model AI yang Saya Bangun?

Agar tidak asal pilih satu metode, saya membandingkan **7 model AI** pada **23.889 ulasan ujian** (data yang disembunyikan saat model belajar):

| Model AI | Penjelasan Sederhana Cara Kerjanya | Akurasi ↑ | Weighted-F1 ↑ | Macro-F1 ↑ | Waktu Latih |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **🏆 SentiLens Hybrid Ensemble** | **Gabungan 3 AI terbaik** *(SVM 45% + LogReg 35% + PyTorch 20%)* ibarat rapat 3 ahli sebelum memutuskan | **87,55%** | **85,39%** | 60,61% | 10,4 dtk |
| TF-IDF + LinearSVC (*SVM*) | Mencari garis pemisah paling tegas di antara 57.587 kata/frasa Indonesia | 87,42% | 85,08% | 59,72% | 1,7 dtk |
| TF-IDF + Logistic Regression | Memberi skor bobot positif/negatif pada tiap kata — cepat & mudah dijelaskan | 87,37% | **85,40%** | 61,24% | 2,2 dtk |
| TF-IDF + Multinomial Naive Bayes | Menghitung peluang kata secara klasik sebagai pembanding awal | 87,20% | 84,92% | 59,28% | 0,01 dtk |
| PyTorch DeepNet (*Deep Learning*) | Jaringan saraf tiruan yang belajar makna kata — **paling peka pada ulasan Netral** | 85,43% | 85,19% | **65,11%** | 6,5 dtk |
| Apache Spark MLlib — LogReg | Model AI yang belajar **paralel langsung di dalam mesin Big Data Spark** | 84,46% | 82,66% | 59,59% | 4,9 dtk |
| Apache Spark MLlib — Naive Bayes | Model probabilistik paralel langsung di dalam mesin Big Data Spark | 81,65% | 82,80% | 63,67% | 0,9 dtk |

### Seberapa Tepat AI pada Tiap Jenis Perasaan? (*SentiLens Hybrid Ensemble*)

| Jenis Ulasan | Jumlah Data Uji | Ketepatan Tebakan *(Precision)* | Daya Tangkap *(Recall)* | Skor Gabungan *(F1)* | Artinya dalam Bahasa Sehari-hari |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 🟢 **Positif (★ 4–5)** | 14.869 | **90,88%** | **93,92%** | **92,37%** | Sangat akurat mengenali pembeli yang puas |
| 🔴 **Negatif (★ 1–2)** | 7.719 | **82,04%** | **89,69%** | **85,69%** | Dari 100 komplain masuk, **~90 komplain langsung tertangkap AI** |
| 🟡 **Netral (★ 3)** | 1.301 *(5,4%)* | 31,33% | 2,00% | 3,76% | Paling sulit ditebak karena jumlah datanya sedikit & isinya sering campuran pujian + keluhan |

> [!TIP]
> **Kenapa hasil ini sudah kuat & apa saran pengembangannya?**
> * Dengan **Akurasi 87,55%** dan **Recall Negatif 89,69%**, sistem sudah sangat andal untuk memisahkan keluhan mendesak dari ratusan ribu ulasan berbahasa gaul Indonesia.
> * Untuk pengembangan lanjutan agar kelas **Netral** dan kalimat sindiran/sarkasme makin akurat, model dapat ditingkatkan memakai *fine-tuning* **IndoBERT** pada GPU.

<p align="center">
  <img src="reports/figures/06_model_comparison_benchmark.png" alt="Perbandingan 7 Model AI" width="90%">
</p>

<details>
<summary><b>🖼️ Klik untuk melihat grafik tambahan (Peta Keluhan per Platform, Tren 2026, & Confusion Matrix)</b></summary>
<br>
<p align="center"><img src="reports/figures/03_aspect_platform_heatmap.png" alt="Peta Panas Keluhan" width="85%"></p>
<p align="center"><img src="reports/figures/04_monthly_sentiment_trend_2026.png" alt="Tren Bulanan 2026" width="85%"></p>
<p align="center"><img src="reports/figures/07_confusion_matrix_and_dl_curve.png" alt="Confusion Matrix & PyTorch Curve" width="85%"></p>
</details>

---

## ✅ 6. Kesimpulan & Rekomendasi Aksi Nyata

1. **Masalah Berhasil Diselesaikan Secara Nyata:** Saya berhasil membuktikan bahwa **Apache Spark** mampu membersihkan dan memetakan **160.607 ulasan asli Indonesia (update 20 Desember 2026)** dalam **12,57 detik**, sementara **SentiLens Hybrid Ensemble** mencapai akurasi **87,55%** dan menangkap hampir **90% keluhan pelanggan secara otomatis**.
2. **Langkah Perbaikan yang Saya Rekomendasikan untuk Tiap E-Commerce:**

| Platform | Keunggulan Saat Ini | Masalah Paling Mendesak | Saran Perbaikan Utama |
| :--- | :--- | :--- | :--- |
| **Tokopedia** | Paling banyak pelanggan loyal (**41,1%**) | Aplikasi error/lemot (**72,0%** neg) & Refund (**77,3%** neg) | Stabilkan aplikasi setelah update & permudah pelacakan refund |
| **Shopee** | Pembeli produk sangat besar (**45,2%**) | Kurir/pengiriman (**57,7%** neg) & Refund (**62,7%** neg) | Perketat standar ketepatan waktu kurir & transparansi klaim COD |
| **Lazada** | Kepuasan produk cukup terjaga | Porsi keluhan tertinggi (**42,9%**), Refund (**68,7%** neg) | Perbaikan menyeluruh pada performa aplikasi & penyelesaian komplain |
| **Blibli** | Paling kuat di kualitas produk (**51,7%**) | Refund (**61,8%** neg) & Layanan CS (**54,1%** neg) | Percepat respon CS sambil menjaga kurasi barang original |

3. **Kegunaan Langsung di Industri:** Sistem ini siap dihubungkan ke operasional harian e-commerce untuk **menyortir tiket CS otomatis** (komplain refund/penipuan langsung diprioritaskan), **mendeteksi bug aplikasi sejak dini**, dan **memantau kualitas kurir serta penjual secara *real-time***.

---

## 🚀 7. Cara Menjalankan Proyek

### Langkah 1 — Instalasi Singkat
Pastikan sudah terpasang **Python 3.10–3.12** dan **Java 17 (OpenJDK 17)** untuk Apache Spark *(macOS: `brew install openjdk@17` · Ubuntu: `sudo apt install openjdk-17-jdk`)*.

```bash
git clone https://github.com/RanzyahAdinata/sentilens-spark.git
cd sentilens-spark

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Langkah 2 — Langsung Buka Dashboard & Coba Tes AI Live *(Paling Cepat!)*
> Hasil analisis dan model prediksi *real-time* (`models_artifacts/sentilens_live_pipeline.joblib`) sudah saya sertakan di repo ini, jadi dashboard langsung bisa dijalankan tanpa menunggu training ulang:
```bash
streamlit run dashboard/app.py
```

### Langkah 3 — (Opsional) Jalankan Ulang Seluruh Pipeline dari Awal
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
│   └── 01_sentilens_end_to_end_analysis.ipynb  # Notebook analisis lengkap dengan seluruh tabel & grafik
├── reports/
│   ├── figures/                             # 9 grafik resolusi tinggi (200 DPI PNG) untuk laporan
│   └── metrics/                             # Hasil audit JSON, evaluasi 7 model, per-kelas, & tabel Spark SQL
├── scripts/
│   ├── download_data.py                     # Unduh 160k+ ulasan asli Indonesia (Play Store Live + HF)
│   └── run_all.py                           # Menjalankan seluruh tahapan pipeline secara otomatis
├── src/
│   ├── config.py                            # Pengaturan path, kamus bahasa gaul Indonesia, & 6 topik layanan
│   ├── etl/
│   │   ├── text_cleaner.py                  # Pembersih teks Bahasa Indonesia & pendeteksi 6 topik
│   │   └── spark_pipeline.py                # Apache Spark ETL, normalisasi slang, & analitik Spark SQL
│   ├── models/
│   │   ├── metrics.py                       # Perhitungan Akurasi, Weighted-F1, Macro-F1, & Confusion Matrix
│   │   ├── customer_behavior_clustering.py  # K-Means pengelompokan 4 tipe perilaku pelanggan per platform
│   │   ├── train_spark_mllib.py             # Pelatihan model teks paralel di Apache Spark MLlib
│   │   └── train_ml_dl.py                   # TF-IDF ML, PyTorch DeepNet, Hybrid Ensemble, & Live Predictor
│   └── visualization/
│       └── generate_charts.py               # Pembuat 9 grafik Bahasa Indonesia
├── requirements.txt
└── README.md
```

**Menjalankan per tahap secara terpisah:**
```bash
python scripts/download_data.py                    # 1. Unduh 160k+ ulasan terbaru Indonesia
python src/etl/spark_pipeline.py                   # 2. Olah Big Data & 6 topik di Apache Spark
python src/models/customer_behavior_clustering.py  # 3. Kelompokkan 4 tipe perilaku (K-Means)
python src/models/train_spark_mllib.py             # 4. Latih model terdistribusi Spark MLlib
python src/models/train_ml_dl.py                   # 5. Latih TF-IDF ML, PyTorch, & Hybrid Ensemble
python src/visualization/generate_charts.py        # 6. Buat 9 grafik ke reports/figures/
```
</details>

---

## 📄 Sumber Dataset
* **Google Play Store Indonesia (*Live*, 2025–20 Desember 2026):** Shopee (`com.shopee.id`), Tokopedia (`com.tokopedia.tkpd`), Lazada (`com.lazada.android`), dan Blibli (`blibli.mobile.commerce`).
* **Tokopedia Product Reviews (Hugging Face):** `farhamu/tokopedia-product-reviews-2019` (40.607 ulasan produk).
