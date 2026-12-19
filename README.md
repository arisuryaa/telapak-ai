# Telapak AI

Aplikasi web untuk **mengenali seseorang dari telapak tangannya** lewat webcam.

1. **Daftar:** seseorang menunjukkan telapak tangannya ke webcam. Sistem mengambil 8 foto dan
   menyimpan "sidik angka" telapaknya.
2. **Scan:** kapan saja, orang itu menunjukkan telapaknya lagi. Sistem menjawab **"Dikenali sebagai
   …"** atau **"Tidak dikenal"**.

Pengenalnya adalah dua model AI (**ResNet50** dan **VGG16**) yang dilatih dengan dataset telapak
tangan **11k Hands**, lalu dipakai bersama (model **Gabungan**).

## Daftar isi

1. [Gambaran singkat](#1-gambaran-singkat)
2. [Cara kerja, langkah demi langkah](#2-cara-kerja-langkah-demi-langkah)
3. [Dataset dan training model](#3-dataset-dan-training-model)
4. [Hasil](#4-hasil)
5. [Isi folder](#5-isi-folder)
6. [Yang perlu dipasang](#6-yang-perlu-dipasang)
7. [Cara menjalankan](#7-cara-menjalankan)
8. [Cara memakai aplikasi](#8-cara-memakai-aplikasi)
9. [Dokumentasi API](#9-dokumentasi-api)
10. [Tes dan format kode](#10-tes-dan-format-kode)
11. [Masalah yang sering muncul](#11-masalah-yang-sering-muncul)
12. [Keterbatasan](#12-keterbatasan)
13. [Istilah](#13-istilah)
14. [Rujukan](#14-rujukan)

---

## 1. Gambaran singkat

```
            ┌──────────── sekali saja, di laptop ber-GPU (training) ────────────┐
 Dataset 11k Hands → potong telapak → latih ResNet50 dan VGG16 → model/*.pt
            └────────────────────────────────────────────────────────────────────┘

            ┌──────────── setiap daftar / scan (aplikasi) ───────────────────────┐
 Webcam → MediaPipe (cari tangan) → cek posisi → potong telapak 128×128
        → ResNet50 + VGG16 → daftar angka (embedding)
        → Daftar: simpan ke MySQL    |    Scan: bandingkan dengan yang tersimpan
            └────────────────────────────────────────────────────────────────────┘
```

| Bagian      | Teknologi                                         |
| ----------- | ------------------------------------------------- |
| Frontend    | React 19, Vite, Tailwind CSS, MediaPipe (browser) |
| Backend     | Python 3.10, Flask, SQLAlchemy, MySQL 8           |
| Pengolahan  | OpenCV, MediaPipe Hands                           |
| Model AI    | PyTorch, ResNet50 dan VGG16 (pretrained ImageNet) |
| Dokumentasi | OpenAPI 3 (Swagger UI)                            |

---

## 2. Cara kerja, langkah demi langkah

Setiap foto dari webcam melewati 6 langkah. Semua langkah ini juga ditampilkan dengan gambar di
halaman **Hasil** aplikasi.

### Langkah 1: Foto dari kamera

Di browser, MediaPipe memantau tangan setiap frame. Foto **baru diambil otomatis** kalau tangan
memenuhi semua syarat: kelima jari terbuka, telapak (bukan punggung tangan) menghadap kamera, jarak
pas, dan tangan diam sekitar 1 detik.

### Langkah 2: Deteksi tangan

Di server, **MediaPipe Hands** (model buatan Google, tidak kita latih) menemukan **21 titik** pada
tangan: pergelangan, pangkal jari, ruas jari, dan ujung jari. Dari titik-titik ini juga ketahuan
apakah itu tangan **kanan atau kiri**.

### Langkah 3: Telapak diluruskan

Garis dari pangkal telunjuk (titik 5) ke pangkal kelingking (titik 17) dipakai sebagai penggaris.
Foto diputar sampai garis itu mendatar, supaya posisi telapak selalu sama walaupun tangan miring.

### Langkah 4: ROI abu-abu

Bagian tengah telapak dipotong: kotak persegi selebar telapak, tepat di bawah pangkal jari. Potongan
ini disebut **ROI** (_Region of Interest_), diubah ke abu-abu, lalu diperkecil ke **128×128 piksel**.
Potongan yang sebagian isinya berada di luar foto ditolak.

### Langkah 5: Model membuat embedding

ROI abu-abu dimasukkan ke model **CNN** (_Convolutional Neural Network_). Hasilnya adalah daftar
angka yang disebut **embedding**, semacam "sidik angka" telapak. Telapak yang sama menghasilkan
angka yang mirip; telapak orang lain menghasilkan angka yang jauh berbeda.

Ada tiga pilihan model:

| Pilihan               | Cara kerja                                                        | Panjang embedding |
| --------------------- | ----------------------------------------------------------------- | ----------------- |
| **Gabungan** (bawaan) | ResNet50 dan VGG16 memproses foto yang sama, jaraknya dirata-rata | 6.144 angka       |
| ResNet50              | ResNet50 saja                                                     | 2.048 angka       |
| VGG16                 | VGG16 saja                                                        | 4.096 angka       |

Kedua model dilatih untuk menebak "foto ini milik class nomor berapa" (lihat
[Dataset](#3-dataset-dan-training-model)). Di aplikasi, **lapisan terakhir (penebak class) dilepas**
dan yang dipakai adalah angka-angka sebelum lapisan itu. Karena itu **orang baru bisa mendaftar tanpa
melatih ulang model**.

Model **Gabungan** menyambung embedding ResNet50 dan VGG16 dengan bobot sama. Secara matematika, jarak
kosinus embedding sambungan ini sama dengan **rata-rata jarak kedua model**. Ibarat dua juri menilai
bersama: kalau satu ragu, yang lain membantu.

### Langkah 6: Pencocokan

Embedding hasil scan dibandingkan dengan setiap tangan terdaftar memakai **jarak kosinus**:
**0 = sama persis**, makin besar makin berbeda.

- Setiap tangan terdaftar punya 8 sampel. Jarak ke sebuah tangan = jarak ke sampelnya yang paling mirip.
- **Tangan kanan hanya dibandingkan dengan tangan kanan**, kiri dengan kiri.
- Hanya tangan yang didaftarkan dengan **model yang sama** yang dibandingkan.
- Jarak terkecil **di bawah batas** → "Dikenali". Di atas batas → "Tidak dikenal".

Batas bawaan tiap model (bisa digeser dengan slider di halaman Scan):

| Model    | Batas dari data validasi (titik EER) | Batas bawaan di aplikasi |
| -------- | ------------------------------------ | ------------------------ |
| Gabungan | 0,39                                 | **0,42**                 |
| ResNet50 | 0,41                                 | **0,44**                 |
| VGG16    | 0,29                                 | **0,32**                 |

Batas di aplikasi sedikit lebih longgar karena foto webcam berbeda dengan foto dataset.

**Privasi:** yang disimpan hanya embedding (daftar angka), ditambah nama, umur, dan status.
**Foto tidak pernah disimpan.**

---

## 3. Dataset dan training model

### Dataset: 11k Hands

[11k Hands](https://sites.google.com/view/11khands) (Afifi, 2019) berisi 11.076 foto tangan dari 190
orang. Setiap foto punya **label resmi** di file `HandInfo.csv`: ID orang, tangan kanan/kiri, dan
sisi telapak (_palmar_) atau punggung (_dorsal_).

Penyiapannya ([training/siapkan_dataset.py](training/siapkan_dataset.py)):

1. Ambil foto **telapak** saja (5.396 foto), buang foto punggung tangan.
2. Potong ROI dengan **fungsi yang sama dengan aplikasi** (`backend/palm.py`), supaya model belajar
   dari potongan yang sama dengan yang datang dari webcam.
3. Buang foto yang tangannya tidak terdeteksi, terpotong keluar foto, atau label kanan/kirinya tidak
   cocok dengan arah telapak.
4. Simpan **satu folder per class**: `data/dataset/<id orang>_<kanan|kiri>/`.

Hasilnya 4.410 potongan telapak. **Class** adalah satu orang dengan satu sisi tangan, jadi tangan
kanan dan kiri orang yang sama adalah dua class berbeda.

### Pembagian data

[training/bagi_dataset.py](training/bagi_dataset.py) mengambil orang yang **kedua tangannya punya
minimal 8 foto**: **106 orang × 2 tangan = 212 class, 3.469 foto**.

| Kelompok | Jumlah | Gunanya                                               |
| -------- | ------ | ----------------------------------------------------- |
| latih    | 2.415  | bahan belajar model                                   |
| validasi | 527    | mengecek kemajuan saat belajar, memilih model terbaik |
| uji      | 527    | nilai akhir, tidak pernah dilihat saat training       |

Pembagian mengikuti **urutan pengambilan foto**, bukan acak: foto awal untuk latih, foto terakhir untuk
uji. Foto yang diambil berurutan hampir kembar, jadi pembagian acak membuat nilai uji terlihat bagus
palsu.

### Training

[training/latih.py](training/latih.py) melatih dua model dengan cara yang sama:

- Model **pretrained ImageNet** (sudah belajar dari 1,2 juta foto umum), lalu lapisan terakhirnya
  diganti supaya menebak 212 class telapak. Ini disebut **fine-tuning**.
- Setiap foto latih diubah sedikit secara acak (diputar ±10°, digeser, kecerahan dan kontras ±30%)
  supaya model tidak menghafal. Ini disebut **augmentasi**.
- Maksimal 30 epoch (`--epoch 30`), batch 32, optimizer AdamW, learning rate 0,0001.
- Setiap epoch diuji dengan data validasi; epoch terbaik disimpan ke `model/<model>.pt`.
- **Early stopping:** training berhenti lebih awal kalau akurasi validasi tidak naik selama 5 epoch
  berturut-turut (`--sabar 5`, bawaan). Bobot yang dipakai tetap dari epoch terbaik. Pakai
  `--sabar 0` untuk mematikannya. Hasilnya ada di [Early stopping](#early-stopping).

Inti proses training, sama untuk setiap batch:

```
1. model menebak class dari 32 foto
2. hitung seberapa salah tebakannya (loss)
3. cari arah perbaikan setiap bobot (backpropagation)
4. setel bobot sedikit ke arah itu (optimizer)
```

---

## 4. Hasil

Semua angka diambil dari file di folder [hasil/](hasil/). Data uji: 527 foto dari 106 orang.

### Akurasi menebak class (training)

| Model    | Akurasi uji | Waktu training (RTX 3050) | Ukuran file |
| -------- | ----------- | ------------------------- | ----------- |
| ResNet50 | 90,3%       | 7,2 menit                 | 96 MB       |
| VGG16    | 90,3%       | 12,9 menit                | 540 MB      |

### Pencocokan seperti di aplikasi

Diukur dengan [training/uji_pencocokan.py](training/uji_pencocokan.py): setiap tangan didaftarkan
dengan 8 foto latih, lalu foto uji di-scan.

| Model        | EER uji (makin kecil makin baik) | Rank-1 uji |
| ------------ | -------------------------------- | ---------- |
| ResNet50     | 4,4%                             | 88,6%      |
| VGG16        | **2,3%**                         | 92,2%      |
| **Gabungan** | 2,6%                             | **93,2%**  |

- **EER**: tingkat kesalahan saat "orang lain diterima" sama besar dengan "pemilik ditolak".
- **Rank-1**: persentase scan yang tangan terdekatnya memang tangan yang benar.
- Jarak antara tangan kanan dan kiri **orang yang sama** rata-rata 0,71 pada model Gabungan, jauh di
  atas batas. Artinya model benar-benar membedakan tangan kanan dan kiri.

### Grafik

Dibuat dengan [training/analisis.py](training/analisis.py), disimpan di [hasil/grafik/](hasil/grafik/).

| Grafik                                                             | Cara membaca                                                                                                      |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| [Loss per epoch](hasil/grafik/01_loss.png)                         | Loss turun cepat sampai epoch 5, lalu mendatar: model sudah belajar.                                              |
| [Akurasi latih vs validasi](hasil/grafik/02_akurasi_per_epoch.png) | Lingkaran = epoch yang disimpan (validasi tertinggi). Selisih latih dan validasi kecil = tidak overfitting parah. |
| [Akurasi uji](hasil/grafik/03_akurasi_uji.png)                     | ResNet50 dan VGG16 sama-sama 90,3% untuk menebak class.                                                           |
| [Pencocokan](hasil/grafik/04_pencocokan.png)                       | VGG16: EER paling kecil. Gabungan: Rank-1 paling besar.                                                           |
| [Sebaran jarak](hasil/grafik/05_sebaran_jarak.png)                 | Tangan sendiri berkumpul di jarak kecil, orang lain di jarak besar. Garis putus-putus = batas.                    |
| [FAR dan FRR](hasil/grafik/06_far_frr.png)                         | Menaikkan batas menurunkan FRR tetapi menaikkan FAR. Titik hitam = EER.                                           |
| [Early stopping](hasil/grafik/07_early_stopping.png)               | Garis putus-putus = training lama (15 epoch). Garis warna = training baru. Garis merah = epoch berhenti.          |

### Perbandingan model

[training/bandingkan_model.py](training/bandingkan_model.py) mencetak ke terminal:

1. **Tabel layer** ResNet50 dan VGG16 untuk satu citra 128×128×3: nama layer, bentuk output
   (tinggi×lebar×saluran), dan jumlah parameter tiap layer.
2. **Tabel perbandingan** ResNet50, VGG16, dan Gabungan: parameter, ukuran file, total waktu latih,
   waktu latih per epoch, waktu proses satu citra, akurasi, EER, dan Rank-1.
3. **Tabel early stopping**: epoch, waktu latih, dan akurasi sebelum dan sesudah early stopping.
4. **Analisis singkat** yang disusun dari angka-angka itu.

Angka training dan pencocokan dibaca dari [hasil/](hasil/), waktu proses diukur langsung.

| Model        | Parameter   | Ukuran file | Total waktu latih | Waktu latih per epoch |
| ------------ | ----------- | ----------- | ----------------- | --------------------- |
| ResNet50     | 23.942.420  | 96,1 MB     | 7,2 menit         | 30,9 detik            |
| VGG16        | 135.129.108 | 540,5 MB    | 12,9 menit        | 48,3 detik            |
| **Gabungan** | 159.071.528 | 636,6 MB    | 20,1 menit        | 79,3 detik            |

Gabungan tidak dilatih sendiri, jadi angkanya jumlah ResNet50 dan VGG16. Waktu proses satu citra
bergantung pada komputer (di RTX 3050: ResNet50 ±11 ms, VGG16 ±8 ms, Gabungan ±19 ms). Waktu
ini tidak searah dengan jumlah perhitungan, karena ResNet50 punya banyak layer kecil yang jalan
berurutan.

### Early stopping

Training dijalankan dengan `--epoch 30 --sabar 5`: berhenti kalau akurasi validasi tidak naik selama
5 epoch berturut-turut. Perbandingan dengan training sebelumnya (15 epoch tetap, tanpa early
stopping, disimpan di [hasil/tanpa_early_stopping/](hasil/tanpa_early_stopping/)):

|                          | ResNet50 tanpa | ResNet50 dengan | VGG16 tanpa | VGG16 dengan |
| ------------------------ | -------------- | --------------- | ----------- | ------------ |
| Epoch maksimal           | 15             | 30              | 15          | 30           |
| Epoch dijalankan         | 15             | 14              | 15          | 16           |
| Epoch terbaik (disimpan) | 14             | 9               | 14          | 11           |
| Berhenti lebih awal      | tidak          | ya              | tidak       | ya           |
| Akurasi validasi terbaik | 98,3%          | 97,7%           | 94,1%       | 95,6%        |
| Akurasi uji              | 93,4%          | 90,3%           | 89,0%       | 90,3%        |

Grafiknya: [hasil/grafik/07_early_stopping.png](hasil/grafik/07_early_stopping.png).

- Kedua model **berhenti lebih awal**: ResNet50 di epoch 14 dan VGG16 di epoch 16. Setelah epoch
  terbaik (9 dan 11), akurasi validasi tidak pernah naik lagi selama 5 epoch, jadi sisa epoch tidak
  berguna dan dihemat.
- Model yang dipakai tetap dari epoch terbaik, bukan dari epoch terakhir. Akurasi validasi epoch
  terakhir lebih rendah (ResNet50 97,0%, VGG16 90,5%).
- Akurasi uji ResNet50 turun dari 93,4% ke 90,3%, sedangkan VGG16 naik dari 89,0% ke 90,3%.
  Perubahan ini belum tentu karena early stopping: training diulang dari awal, dan hasil tiap
  training sedikit berbeda (komputasi GPU tidak persis sama tiap kali, terlihat dari akurasi epoch 1
  yang sudah berbeda).
- Waktu latih ResNet50 hampir sama (7,5 menit ke 7,2 menit), karena hanya 1 epoch yang dihemat.
  Waktu latih VGG16 turun dari 25,4 menit ke 12,9 menit, tetapi hanya sebagian dari itu berasal dari
  early stopping: waktu per epoch VGG16 juga turun dari 101 detik ke 48 detik karena kondisi
  komputer (misalnya beban GPU atau suhu) kemungkinan berbeda saat dua training itu dijalankan. Waktu per epoch sebaiknya yang dibandingkan.
- Dengan `--sabar 3`, VGG16 pada training lama akan berhenti di epoch 9 dengan validasi 91,1%,
  padahal epoch 14 mencapai 94,1%. Karena akurasi validasi VGG16 naik turun, `sabar` yang terlalu
  kecil berisiko menghentikan training terlalu cepat. Itu alasan bawaannya 5.

### Kesimpulan

- **ResNet50** paling ringan dan paling cepat dilatih, tetapi paling lemah untuk pencocokan.
- **VGG16** EER paling kecil (2,3%), tetapi 5 kali lebih besar dan lebih lama dilatih.
- **Gabungan** Rank-1 paling tinggi (93,2%), tetapi EER-nya sedikit di atas VGG16 (2,6%) dan ukuran,
  waktu latih, serta waktu proses (±19 ms per foto) paling besar karena memakai dua model.

---

## 5. Isi folder

```
telapak-ai/
├── backend/                  API Flask (Python)
│   ├── app.py                semua endpoint API; jalankan file ini untuk menyalakan backend
│   ├── model.py              memuat ResNet50 dan VGG16, membuat embedding, model gabungan, batas
│   ├── palm.py               deteksi tangan (MediaPipe), potong ROI
│   ├── validation.py         aturan tangan: jari terbuka, telapak menghadap kamera, kualitas foto
│   ├── pipeline.py           menjalankan langkah 1–5 untuk satu foto
│   ├── matching.py           jarak kosinus antara embedding
│   ├── steps.py              menyusun kartu langkah untuk halaman Hasil
│   ├── db.py                 tabel MySQL (orang, tangan) dan fungsi datanya
│   ├── openapi.yaml          dokumentasi API
│   ├── requirements.txt      daftar paket Python
│   ├── .env.example          contoh pengaturan database
│   └── tests/                tes otomatis (pytest)
├── frontend/                 aplikasi web (React + Vite + Tailwind)
│   ├── src/pages/            halaman Scan, Hasil, Daftar, Data terdaftar, Detail orang
│   ├── src/components/       kamera, pilihan model, grafik jarak, komponen tampilan
│   ├── src/hooks/            MediaPipe di browser
│   ├── src/lib/              pemanggil API dan aturan tangan di browser
│   └── scripts/              menyiapkan file MediaPipe ke public/ (otomatis saat npm install)
├── training/                 menyiapkan dataset, melatih, dan menguji model
│   ├── siapkan_dataset.py    11k Hands → data/dataset/<id>_<kanan|kiri>/
│   ├── bagi_dataset.py       data/dataset → data/split/{latih,validasi,uji}/
│   ├── latih.py              melatih ResNet50 atau VGG16
│   ├── uji_pencocokan.py     mengukur EER dan memilih batas
│   ├── bandingkan_model.py   mencetak layer, parameter, waktu, dan akurasi tiap model
│   └── analisis.py           membuat grafik ke hasil/grafik/
├── hasil/                    angka dan grafik hasil training dan pengujian (ikut git)
├── data/                     dataset (TIDAK ikut git, terlalu besar)
├── model/                    file model hasil training (TIDAK ikut git, terlalu besar)
├── pyproject.toml            pengaturan Black (perapi kode Python)
└── .prettierrc.json          pengaturan Prettier (perapi kode JavaScript, CSS, Markdown)
```

---

## 6. Yang perlu dipasang

| Software   | Versi yang diuji  | Catatan                                                                |
| ---------- | ----------------- | ---------------------------------------------------------------------- |
| Windows    | 10/11             |                                                                        |
| Python     | 3.10              | `mediapipe` dikunci ke 0.10.14 dan `numpy` di bawah 2                  |
| Node.js    | 20 ke atas        |                                                                        |
| MySQL      | 8 (lewat Laragon) |                                                                        |
| GPU NVIDIA | RTX 3050 6 GB     | hanya untuk **training**; aplikasi bisa jalan tanpa GPU (lebih lambat) |
| Webcam     | apa saja          | browser harus diberi izin kamera                                       |

---

## 7. Cara menjalankan

Semua perintah dijalankan dari **folder proyek** (`telapak-ai/`) di Command Prompt atau PowerShell,
kecuali disebut lain.

### 7.1 Persiapan (sekali saja)

```bash
# 1. Ambil kode
git clone https://github.com/arisuryaa/telapak-ai.git
cd telapak-ai

# 2. Buat lingkungan Python
python -m venv .venv

# 3. Pasang PyTorch versi GPU (CUDA) dulu, supaya training memakai GPU
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 4. Pasang paket Python lainnya
.venv\Scripts\python -m pip install -r backend\requirements.txt

# 5. Pasang paket frontend (butuh internet: sekaligus mengunduh model MediaPipe untuk browser)
cd frontend
npm install
cd ..

# 6. Pengaturan database
copy backend\.env.example backend\.env
```

Isi `backend/.env` cukup satu baris, dan biasanya tidak perlu diubah:

```
DATABASE_URL=mysql+pymysql://root:@localhost:3306/telapak_ai
```

Database `telapak_ai` dan tabel-tabelnya **dibuat otomatis** saat backend pertama kali jalan.

### 7.2 Mendapatkan file model

File model (`model/resnet50.pt` 96 MB dan `model/vgg16.pt` 540 MB) **tidak ikut git** karena
terlalu besar. Pilih salah satu:

**Pilihan A: salin dari pemilik proyek (paling cepat).** Minta kedua file itu, lalu taruh di folder
`model/`:

```
telapak-ai/model/resnet50.pt
telapak-ai/model/vgg16.pt
```

**Pilihan B: latih sendiri** (butuh GPU NVIDIA, total sekitar 45 menit).

1. Buka [halaman 11k Hands](https://sites.google.com/view/11khands), unduh **Hand images** (±632 MB)
   dan metadata **(\*.csv)**.
2. Taruh di `data/11k/` sehingga isinya:
   ```
   data/11k/HandInfo.csv
   data/11k/Hands/Hand_0000002.jpg ... (11.076 foto)
   ```
3. Jalankan berurutan:

```bash
.venv\Scripts\python training\siapkan_dataset.py                  # ±5 menit, hasil: data/dataset/
.venv\Scripts\python training\bagi_dataset.py                     # beberapa detik, hasil: data/split/
.venv\Scripts\python training\latih.py --model resnet50           # ±8 menit
.venv\Scripts\python training\latih.py --model vgg16              # ±25 menit
.venv\Scripts\python training\uji_pencocokan.py --model gabungan  # ±3 menit, EER dan batas
```

Untuk grafik analisis (opsional):

```bash
.venv\Scripts\python training\uji_pencocokan.py --model resnet50  # juga untuk vgg16
.venv\Scripts\python training\analisis.py                         # ±2 menit, hasil: hasil/grafik/
```

Untuk mencetak tabel layer dan perbandingan model ke terminal (butuh hasil di atas):

```bash
.venv\Scripts\python training\bandingkan_model.py              # lengkap: semua layer + perbandingan
.venv\Scripts\python training\bandingkan_model.py --ringkas    # layer Conv, Linear, dan pooling saja
.venv\Scripts\python training\bandingkan_model.py --tanpa-layer  # hanya tabel perbandingan
```

Hasil angkanya tersimpan di `hasil/`. Perintah `uji_pencocokan.py` juga bisa dijalankan dengan
`--model resnet50` atau `--model vgg16`.

### 7.3 Menjalankan aplikasi

Butuh **tiga hal menyala bersamaan**:

**1. MySQL.** Buka Laragon, klik **Start All** (atau minimal MySQL).

**2. Backend** (terminal pertama):

```bash
cd backend
..\.venv\Scripts\python app.py
```

Tunggu sampai muncul `Memuat model: gabungan, resnet50, vgg16` lalu `Running on http://127.0.0.1:5000`.
Pertama kali memuat model butuh beberapa detik.

**3. Frontend** (terminal kedua):

```bash
cd frontend
npm run dev
```

Lalu buka **http://localhost:5173** di browser (Chrome disarankan).

Untuk mematikan, tekan `Ctrl + C` di kedua terminal.

---

## 8. Cara memakai aplikasi

| Halaman            | Alamat    | Isinya                                                                     |
| ------------------ | --------- | -------------------------------------------------------------------------- |
| **Scan**           | `/`       | Pilih model dan batas, lalu tunjukkan telapak. Foto diambil otomatis.      |
| **Hasil**          | `/hasil`  | Jawaban (dikenali/tidak), lalu 6 langkah pemrosesan lengkap dengan gambar. |
| **Daftar**         | `/daftar` | Pilih model, isi data diri, pilih tangan kanan/kiri, lalu ambil 8 sampel.  |
| **Data terdaftar** | `/data`   | Daftar orang dan tangan yang terdaftar (beserta modelnya); bisa dihapus.   |

### Mencoba pertama kali

1. Buka **Daftar**. Biarkan model **Gabungan**, isi nama dan umur, pilih **tangan kanan**, centang
   persetujuan, klik **Nyalakan kamera dan mulai**.
2. Izinkan akses kamera. Tunjukkan telapak kanan sekitar 30–50 cm dari kamera, jari terbuka, lalu
   tahan diam. Delapan sampel diambil otomatis.
3. Buka **Scan**, pastikan model yang sama (**Gabungan**), lalu tunjukkan telapak kanan lagi.
4. Halaman Hasil menampilkan **"Dikenali sebagai …"** beserta 6 langkahnya.

Tips:

- Daftar dan scan di **tempat dan pencahayaan yang sama** memberi hasil terbaik.
- Satu orang bisa didaftarkan untuk **setiap model**. Scan dengan VGG16 hanya mencari orang yang
  didaftarkan dengan VGG16, begitu juga model lainnya.
- Kalau pemilik sering ditolak, geser slider **Batas kecocokan** sedikit ke kanan (lebih longgar).

---

## 9. Dokumentasi API

Saat backend menyala, buka **http://127.0.0.1:5000/api/docs**. Semua endpoint bisa dicoba langsung
dari halaman itu (tombol **Try it out**). Spesifikasinya ada di [backend/openapi.yaml](backend/openapi.yaml).

| Endpoint                       | Kegunaan                                                     |
| ------------------------------ | ------------------------------------------------------------ |
| `GET /api/pengaturan`          | model yang tersedia dan batas bawaan tiap model              |
| `POST /api/sampel`             | proses satu foto sampel saat mendaftar, kembalikan embedding |
| `POST /api/scan`               | kenali pemilik telapak dari satu foto                        |
| `GET /api/orang`               | daftar semua orang terdaftar                                 |
| `POST /api/orang`              | simpan tangan seseorang (orang baru atau yang sudah ada)     |
| `DELETE /api/orang`            | hapus semua orang                                            |
| `GET /api/orang/{orang_id}`    | detail satu orang                                            |
| `DELETE /api/orang/{orang_id}` | hapus satu orang                                             |

---

## 10. Tes dan format kode

```bash
# Tes backend (memakai SQLite di memori, tidak butuh MySQL)
cd backend
..\.venv\Scripts\python -m pytest -q
cd ..

# Tes frontend
cd frontend
npm test
cd ..

# Merapikan kode Python (Black), dari folder proyek
.venv\Scripts\python -m black backend training

# Merapikan JavaScript, CSS, OpenAPI, dan README (Prettier)
cd frontend
npm run format
```

Tes backend memakai SQLite di memori dan pengenal tiruan, jadi tidak membutuhkan MySQL maupun file model.

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. _CVPR_. (ResNet)
- Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). ArcFace: Additive angular margin loss for deep face recognition. _CVPR_. (ArcFace)

## 14. Rujukan

- Afifi, M. (2019). 11K Hands: Gender recognition and biometric identification using a large dataset
  of hand images. _Multimedia Tools and Applications_, 78(15), 20835–20854.
  https://doi.org/10.1007/s11042-019-7424-8 (dataset)
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. _CVPR_.
  (ResNet)
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image
  recognition. _ICLR_. (VGG)
- Zhang, F., dkk. (2020). MediaPipe Hands: On-device real-time hand tracking. _arXiv:2006.10214_.
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. _Graphics Gems IV_. (CLAHE)
