"""model.py - model pengenal telapak yang dipakai aplikasi (ResNet50 dan VGG16).

Model dilatih di training/latih.py sebagai klasifikasi: menebak 1 dari 212 class (orang + sisi
tangan) dataset 11k Hands. Orang yang mendaftar di aplikasi tidak ada di dataset itu, jadi
aplikasi tidak memakai tebakan class-nya. Lapisan terakhir (penebak class) dilepas, dan keluaran
lapisan sebelumnya dipakai sebagai embedding: daftar angka yang menggambarkan ciri telapak.
Telapak yang sama menghasilkan embedding yang mirip, jadi orang baru bisa dikenali tanpa training
ulang.

Model "gabungan" memakai ResNet50 dan VGG16 bersamaan pada foto yang sama. Kedua embedding
disambung dengan bobot sama, sehingga jarak kosinus gabungan = rata-rata jarak kedua model.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

FOLDER_MODEL = Path(__file__).resolve().parent.parent / "model"
PERANGKAT = "cuda" if torch.cuda.is_available() else "cpu"

# Model yang bisa dipilih di aplikasi, urut dari yang dipakai bawaan.
SEMUA_MODEL = ["gabungan", "resnet50", "vgg16"]
GABUNGAN = ["resnet50", "vgg16"]  # model yang dipakai bersamaan oleh "gabungan"

# Batas jarak bawaan tiap model. Dipilih di titik EER data validasi (training/uji_pencocokan.py,
# hasil/pencocokan_<model>.json), lalu dinaikkan sedikit karena foto webcam.
BATAS_BAWAAN = {"resnet50": 0.45, "vgg16": 0.35, "gabungan": 0.42}

# Sama dengan training: gambar dinormalisasi dengan rata-rata dan simpangan ImageNet.
RATA_IMAGENET = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
SIMPANGAN_IMAGENET = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_dimuat = {}  # model yang sudah dimuat, supaya tiap model hanya dimuat sekali


def model_tersedia():
    """Nama model yang bisa dipakai, misalnya ["gabungan", "resnet50", "vgg16"].

    resnet50 dan vgg16 tersedia kalau file hasil training-nya ada; gabungan kalau keduanya ada.
    """
    ada = [nama for nama in GABUNGAN if (FOLDER_MODEL / f"{nama}.pt").exists()]
    return (["gabungan"] if ada == GABUNGAN else []) + ada


def _muat_model(nama):
    if nama not in _dimuat:
        data = torch.load(FOLDER_MODEL / f"{nama}.pt", map_location="cpu", weights_only=True)
        jumlah_class = len(data["class"])
        # Bentuk modelnya dibuat sama dengan saat training, lalu bobot hasil training dimasukkan.
        if nama == "resnet50":
            model = models.resnet50()
            model.fc = nn.Linear(model.fc.in_features, jumlah_class)
            model.load_state_dict(data["bobot"])
            model.fc = nn.Identity()  # lepas penebak class -> keluarannya 2048 angka
        else:
            model = models.vgg16()
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, jumlah_class)
            model.load_state_dict(data["bobot"])
            model.classifier[6] = nn.Identity()  # lepas penebak class -> keluarannya 4096 angka
        _dimuat[nama] = model.eval().to(PERANGKAT)
    return _dimuat[nama]


def muat_semua():
    """Muat semua model yang tersedia sekarang, supaya scan pertama tidak lambat."""
    for nama in model_tersedia():
        if nama != "gabungan":
            _muat_model(nama)


def buat_embedding(roi, nama):
    """roi: numpy array abu-abu 128x128 (dari palm.potong_roi).
    nama: "resnet50", "vgg16", atau "gabungan".

    Kembalikan list angka (embedding) dengan panjang vektor 1.
    """
    if nama == "gabungan":
        # Tiap embedding panjangnya 1; dikali 1/akar(2) supaya sambungannya juga panjang 1.
        # Akibatnya kosinus gabungan = (kosinus ResNet50 + kosinus VGG16) / 2.
        bagian = [np.array(buat_embedding(roi, n)) / np.sqrt(len(GABUNGAN)) for n in GABUNGAN]
        return np.concatenate(bagian).tolist()

    gambar = torch.from_numpy(roi).float().div(255)  # 0..255 -> 0..1
    gambar = gambar.expand(3, -1, -1)  # abu-abu -> 3 saluran warna, seperti saat training
    gambar = (gambar - RATA_IMAGENET) / SIMPANGAN_IMAGENET
    with torch.no_grad():
        embedding = _muat_model(nama)(gambar.unsqueeze(0).to(PERANGKAT))[0].cpu().numpy()
    return (embedding / np.linalg.norm(embedding)).tolist()
