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

Setiap foto dari webcam melewati 7 langkah. Semua langkah ini juga ditampilkan dengan gambar di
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

### Langkah 5: Garis telapak (Otsu)

Untuk menampilkan garis-garis telapak, ROI diolah dengan:

1. **CLAHE**: mempertegas kontras.
2. **Black-hat**: menonjolkan bagian gelap yang tipis (garis), mengabaikan bayangan yang lebar.
3. **Otsu**: memilih batas otomatis untuk memisahkan garis dari kulit, hasilnya hitam-putih.
4. Bintik kecil (< 40 piksel) dibuang karena garis telapak itu panjang.

Langkah ini untuk **visualisasi**. Model tetap menerima ROI abu-abu, karena dari eksperimen (lihat
[Hasil](#4-hasil)) input hitam-putih membuat akurasi turun.

### Langkah 6: Model membuat embedding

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

### Langkah 7: Pencocokan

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
| ResNet50 | 0,42                                 | **0,45**                 |
| VGG16    | 0,32                                 | **0,35**                 |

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
- 15 epoch, batch 32, optimizer AdamW, learning rate 0,0001.
- Setiap epoch diuji dengan data validasi; epoch terbaik disimpan ke `model/<model>.pt`.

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

| Model    | Input       | Akurasi uji | Waktu training (RTX 3050) | Ukuran file |
| -------- | ----------- | ----------- | ------------------------- | ----------- |
| ResNet50 | ROI abu-abu | **93,4%**   | 7,5 menit                 | 96 MB       |
| VGG16    | ROI abu-abu | 89,0%       | 25,4 menit                | 540 MB      |
| ResNet50 | garis Otsu  | 86,5%       | 7,0 menit                 | 96 MB       |

### Pencocokan seperti di aplikasi

Diukur dengan [training/uji_pencocokan.py](training/uji_pencocokan.py): setiap tangan didaftarkan
dengan 8 foto latih, lalu foto uji di-scan.

| Model        | EER uji (makin kecil makin baik) | Rank-1 uji |
| ------------ | -------------------------------- | ---------- |
| ResNet50     | 4,4%                             | 91,1%      |
| VGG16        | 2,5%                             | 92,0%      |
| **Gabungan** | **1,7%**                         | **95,5%**  |

- **EER**: tingkat kesalahan saat "orang lain diterima" sama besar dengan "pemilik ditolak".
- **Rank-1**: persentase scan yang tangan terdekatnya memang tangan yang benar.
- Jarak antara tangan kanan dan kiri **orang yang sama** rata-rata 0,68 pada model Gabungan, jauh di
  atas batas. Artinya model benar-benar membedakan tangan kanan dan kiri.

### Kesimpulan

- **ResNet50** paling akurat menebak class dan paling ringan.
- **VGG16** lebih baik untuk pencocokan, tetapi 5 kali lebih besar dan 3 kali lebih lama dilatih.
- **Gabungan** paling akurat untuk pencocokan, dengan waktu proses ±18 ms per foto.
- **Otsu** sebagai input model menurunkan akurasi (93,4% → 86,5%), karena gambar hitam-putih membuang
  tekstur kulit. Otsu dipakai untuk menampilkan garis telapak saja.

---

## 5. Isi folder

```
telapak-ai/
├── backend/                  API Flask (Python)
│   ├── app.py                semua endpoint API; jalankan file ini untuk menyalakan backend
│   ├── model.py              memuat ResNet50 dan VGG16, membuat embedding, model gabungan, batas
│   ├── palm.py               deteksi tangan (MediaPipe), potong ROI, garis telapak (Otsu)
│   ├── validation.py         aturan tangan: jari terbuka, telapak menghadap kamera, kualitas foto
│   ├── pipeline.py           menjalankan langkah 1–6 untuk satu foto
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
│   └── uji_pencocokan.py     mengukur EER dan memilih batas
├── hasil/                    angka hasil training dan pengujian (ikut git)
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
| **Hasil**          | `/hasil`  | Jawaban (dikenali/tidak), lalu 7 langkah pemrosesan lengkap dengan gambar. |
| **Daftar**         | `/daftar` | Pilih model, isi data diri, pilih tangan kanan/kiri, lalu ambil 8 sampel.  |
| **Data terdaftar** | `/data`   | Daftar orang dan tangan yang terdaftar (beserta modelnya); bisa dihapus.   |

### Mencoba pertama kali

1. Buka **Daftar**. Biarkan model **Gabungan**, isi nama dan umur, pilih **tangan kanan**, centang
   persetujuan, klik **Nyalakan kamera dan mulai**.
2. Izinkan akses kamera. Tunjukkan telapak kanan sekitar 30–50 cm dari kamera, jari terbuka, lalu
   tahan diam. Delapan sampel diambil otomatis.
3. Buka **Scan**, pastikan model yang sama (**Gabungan**), lalu tunjukkan telapak kanan lagi.
4. Halaman Hasil menampilkan **"Dikenali sebagai …"** beserta 7 langkahnya.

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

Tes model sungguhan (`backend/tests/test_model.py`) otomatis dilewati kalau file model belum ada.

---

## 11. Masalah yang sering muncul

| Gejala                                                          | Penyebab dan solusi                                                                                                                                                                                                       |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend berhenti dengan pesan **"MySQL tidak bisa dihubungi"**  | MySQL belum menyala. Buka Laragon, klik **Start All**, lalu jalankan backend lagi.                                                                                                                                        |
| Aplikasi menampilkan **"File model belum ada"**                 | Folder `model/` kosong. Ikuti [7.2](#72-mendapatkan-file-model).                                                                                                                                                          |
| Error **"An Application Control policy has blocked this file"** | Windows (Smart App Control) memblokir file DLL sebuah paket Python. Sering hilang kalau perintahnya diulang. Untuk Black, pasang versi tanpa DLL: `.venv\Scripts\python -m pip install --no-binary black black==24.10.0`. |
| Kamera tidak muncul                                             | Izinkan akses kamera di browser (ikon gembok di address bar), tutup aplikasi lain yang memakai kamera, lalu muat ulang halaman. Buka lewat `http://localhost:5173`, bukan alamat IP.                                      |
| **"Detektor tangan gagal dimuat"** di halaman kamera            | File MediaPipe belum terunduh saat `npm install`. Jalankan `npm run prepare-mediapipe` di folder `frontend` dengan internet menyala.                                                                                      |
| Scan sering **"Tidak dikenal"** padahal orangnya benar          | Geser slider batas sedikit ke kanan, atau daftar ulang di tempat dan pencahayaan yang sama dengan saat scan.                                                                                                              |
| Training sangat lambat                                          | PyTorch tidak memakai GPU. Cek dengan `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"`. Kalau `False`, ulangi langkah 3 di [7.1](#71-persiapan-sekali-saja).                                    |

---

## 12. Keterbatasan

- Foto 11k Hands diambil dalam **satu sesi** dengan kamera dan latar putih yang sama, jadi akurasi di
  dunia nyata (webcam, hari berbeda, cahaya berbeda) bisa lebih rendah daripada angka di atas.
- Pengujian webcam baru dilakukan pada tangan **satu orang**.
- Belum ada **anti-pemalsuan**: foto telapak yang ditunjukkan dari layar HP bisa saja lolos.
- Ini **prototipe tugas akhir**, belum layak dipakai sebagai pengaman sungguhan.

---

## 13. Istilah

| Istilah                      | Arti singkat                                                                                      |
| ---------------------------- | ------------------------------------------------------------------------------------------------- |
| **Model**                    | "Fungsi" berisi jutaan angka (bobot) yang disetel lewat training: foto masuk, jawaban keluar.     |
| **CNN**                      | Jenis model untuk gambar; memakai filter kecil yang digeser ke seluruh gambar untuk mencari pola. |
| **ResNet50 / VGG16**         | Dua jenis CNN terkenal. ResNet50: 50 lapisan dengan jalan pintas. VGG16: 16 lapisan bertumpuk.    |
| **Pretrained / fine-tuning** | Model yang sudah belajar dari ImageNet, lalu dilatih ulang dengan foto telapak.                   |
| **Class**                    | Kategori jawaban. Di sini: satu orang dengan satu sisi tangan (212 class).                        |
| **Label**                    | Jawaban benar untuk satu foto. Di sini: nama folder tempat foto itu berada.                       |
| **Epoch**                    | Satu putaran belajar atas seluruh data latih.                                                     |
| **Loss**                     | Angka yang menunjukkan seberapa salah model. Harus turun selama training.                         |
| **ROI**                      | _Region of Interest_: potongan bagian tengah telapak.                                             |
| **Embedding**                | Daftar angka yang menggambarkan ciri telapak; yang disimpan dan dibandingkan.                     |
| **Jarak kosinus**            | Seberapa berbeda dua embedding. 0 = sama persis.                                                  |
| **Batas**                    | Jarak maksimal supaya dianggap orang yang sama.                                                   |
| **FAR / FRR**                | Persentase orang lain yang salah diterima / pemilik yang salah ditolak.                           |
| **EER**                      | Tingkat kesalahan saat FAR = FRR. Satu angka untuk membandingkan sistem; makin kecil makin baik.  |
| **Rank-1**                   | Persentase scan yang tangan terdekatnya memang tangan yang benar.                                 |
| **Otsu**                     | Cara otomatis memilih batas kecerahan untuk mengubah gambar menjadi hitam-putih.                  |

---

## 14. Rujukan

- Afifi, M. (2019). 11K Hands: Gender recognition and biometric identification using a large dataset
  of hand images. _Multimedia Tools and Applications_, 78(15), 20835–20854.
  https://doi.org/10.1007/s11042-019-7424-8 (dataset)
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. _CVPR_.
  (ResNet)
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image
  recognition. _ICLR_. (VGG)
- Zhang, F., dkk. (2020). MediaPipe Hands: On-device real-time hand tracking. _arXiv:2006.10214_.
- Otsu, N. (1979). A threshold selection method from gray-level histograms. _IEEE Transactions on
  Systems, Man, and Cybernetics_, 9(1), 62–66.
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. _Graphics Gems IV_. (CLAHE)
