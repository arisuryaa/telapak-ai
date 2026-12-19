"""Model pengenal telapak: ResNet50, VGG16, dan gabungan keduanya.

Model dilatih menebak 1 dari 212 class (training/latih.py). Di aplikasi, lapisan penebak class
dilepas, jadi keluarannya adalah embedding: deretan angka ciri telapak. Karena itu orang baru
bisa didaftarkan tanpa training ulang.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

FOLDER_MODEL = Path(__file__).resolve().parent.parent / "model"
PERANGKAT = "cuda" if torch.cuda.is_available() else "cpu"

SEMUA_MODEL = ["gabungan", "resnet50", "vgg16"]
GABUNGAN = ["resnet50", "vgg16"]

# Dari titik EER data validasi (hasil/pencocokan_<model>.json), dinaikkan sedikit untuk webcam
BATAS_BAWAAN = {"resnet50": 0.44, "vgg16": 0.32, "gabungan": 0.42}

# Normalisasi ImageNet, sama dengan saat training
RATA_IMAGENET = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
SIMPANGAN_IMAGENET = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_dimuat = {}  # cache: tiap model dimuat sekali


# Daftar model yang berkas .pt-nya ada ("gabungan" butuh kedua berkas).
def model_tersedia():
    """Model yang file .pt-nya ada. "gabungan" butuh keduanya."""
    ada = [nama for nama in GABUNGAN if (FOLDER_MODEL / f"{nama}.pt").exists()]

    return (["gabungan"] if ada == GABUNGAN else []) + ada
    # ["gabungan", "resnet50", "vgg16"]   kedua berkas ada
    # ["resnet50"]                        hanya satu berkas ada
    # []                                  belum ada berkas model


# Memuat satu model dari berkas .pt, lalu melepas lapisan klasifikasi supaya keluarannya embedding.
def _muat_model(nama):
    if nama in _dimuat:
        return _dimuat[nama]

    data = torch.load(FOLDER_MODEL / f"{nama}.pt", map_location="cpu", weights_only=True)
    jumlah_class = len(data["class"])

    # Bentuk model dibuat sama dengan saat training, lalu bobotnya dimasukkan
    if nama == "resnet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, jumlah_class)
        model.load_state_dict(data["bobot"])
        model.fc = nn.Identity()  # lepas penebak class -> 2048 angka
    else:
        model = models.vgg16()
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, jumlah_class)
        model.load_state_dict(data["bobot"])
        model.classifier[6] = nn.Identity()  # lepas penebak class -> 4096 angka

    _dimuat[nama] = model.eval().to(PERANGKAT)

    return _dimuat[nama]
    # ResNet50 dengan fc = Identity() (keluaran 2048 angka), mode inferensi, sudah di GPU/CPU


# Memuat ResNet50 dan VGG16 ke memori saat server dinyalakan supaya scan pertama tidak lambat.
def muat_semua():
    """Muat model di awal supaya scan pertama tidak lambat."""
    for nama in model_tersedia():
        if nama != "gabungan":
            _muat_model(nama)
    # tidak mengembalikan apa-apa; kedua model sudah tersimpan di cache _dimuat


# Mengubah satu ROI abu-abu 128x128 menjadi embedding (daftar angka berpanjang vektor 1).
def buat_embedding(roi, nama):
    """ROI abu-abu 128x128 -> embedding (list angka, panjang vektor 1)."""
    if nama == "gabungan":
        # Dikali 1/akar(2) supaya jarak gabungan = rata-rata jarak kedua model
        bagian = [np.array(buat_embedding(roi, n)) / np.sqrt(len(GABUNGAN)) for n in GABUNGAN]
        return np.concatenate(bagian).tolist()

    gambar = torch.from_numpy(roi).float().div(255)  # 0..255 -> 0..1
    gambar = gambar.expand(3, -1, -1)  # abu-abu -> 3 saluran warna
    gambar = (gambar - RATA_IMAGENET) / SIMPANGAN_IMAGENET

    with torch.no_grad():
        embedding = _muat_model(nama)(gambar.unsqueeze(0).to(PERANGKAT))[0].cpu().numpy()

    return (embedding / np.linalg.norm(embedding)).tolist()
    # "resnet50"  ->  daftar 2048 angka, panjang vektor 1   (mis. [0.0, 0.011, 0.0, ...])
    # "vgg16"     ->  daftar 4096 angka
    # "gabungan"  ->  daftar 6144 angka (2048 + 4096, masing-masing dibagi akar 2)
