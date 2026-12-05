"""model.py - model pengenal telapak yang dipakai aplikasi.

Model dilatih di training/latih.py sebagai klasifikasi: menebak 1 dari 212 class (orang + sisi
tangan) dataset 11k Hands. Orang yang mendaftar di aplikasi tidak ada di dataset itu, jadi
aplikasi tidak memakai tebakan class-nya. Lapisan terakhir (penebak class) dilepas, dan keluaran
lapisan sebelumnya dipakai sebagai embedding: daftar angka yang menggambarkan ciri telapak.
Telapak yang sama menghasilkan embedding yang mirip, jadi orang baru bisa dikenali tanpa training
ulang.

Ganti NAMA_MODEL ke "vgg16" untuk memakai VGG16 (file model/vgg16.pt).
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models

NAMA_MODEL = "resnet50"
FILE_MODEL = Path(__file__).resolve().parent.parent / "model" / f"{NAMA_MODEL}.pt"
PERANGKAT = "cuda" if torch.cuda.is_available() else "cpu"

# Sama dengan training: gambar dinormalisasi dengan rata-rata dan simpangan ImageNet.
RATA_IMAGENET = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
SIMPANGAN_IMAGENET = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

_model = None  # dimuat sekali, saat pertama dipakai


def model_siap():
    """True kalau file hasil training sudah ada."""
    return FILE_MODEL.exists()


def _muat_model():
    global _model
    if _model is None:
        data = torch.load(FILE_MODEL, map_location="cpu", weights_only=True)
        jumlah_class = len(data["class"])
        # Bentuk modelnya dibuat sama dengan saat training, lalu bobot hasil training dimasukkan.
        if NAMA_MODEL == "resnet50":
            model = models.resnet50()
            model.fc = nn.Linear(model.fc.in_features, jumlah_class)
            model.load_state_dict(data["bobot"])
            model.fc = nn.Identity()  # lepas penebak class -> keluarannya 2048 angka
        else:
            model = models.vgg16()
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, jumlah_class)
            model.load_state_dict(data["bobot"])
            model.classifier[6] = nn.Identity()  # lepas penebak class -> keluarannya 4096 angka
        _model = model.eval().to(PERANGKAT)
    return _model


def buat_embedding(roi):
    """roi: numpy array abu-abu 128x128 (dari palm.potong_roi).

    Kembalikan list angka (embedding) dengan panjang vektor 1.
    """
    gambar = torch.from_numpy(roi).float().div(255)  # 0..255 -> 0..1
    gambar = gambar.expand(3, -1, -1)  # abu-abu -> 3 saluran warna, seperti saat training
    gambar = (gambar - RATA_IMAGENET) / SIMPANGAN_IMAGENET
    with torch.no_grad():
        embedding = _muat_model()(gambar.unsqueeze(0).to(PERANGKAT))[0].cpu().numpy()
    return (embedding / np.linalg.norm(embedding)).tolist()
