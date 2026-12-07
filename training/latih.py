"""Latih ResNet50 atau VGG16 untuk menebak class (orang + sisi tangan) dari ROI telapak.

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\latih.py --model resnet50
  .venv\\Scripts\\python training\\latih.py --model vgg16
  .venv\\Scripts\\python training\\latih.py --model resnet50 --input otsu

Hasil: model/<nama>.pt, hasil/<nama>_riwayat.csv, hasil/<nama>_hasil.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_SPLIT = FOLDER_PROYEK / "data" / "split"
FOLDER_MODEL = FOLDER_PROYEK / "model"
FOLDER_HASIL = FOLDER_PROYEK / "hasil"

sys.path.insert(0, str(FOLDER_PROYEK / "backend"))  # supaya bisa import kode backend
import palm  # noqa: E402

# Normalisasi yang dipakai saat model dilatih dengan ImageNet
RATA_IMAGENET = [0.485, 0.456, 0.406]
SIMPANGAN_IMAGENET = [0.229, 0.224, 0.225]


def ke_garis_otsu(gambar):
    """ROI -> garis telapak hitam-putih (fungsi yang sama dengan aplikasi)."""
    abu = np.array(gambar.convert("L"))

    return Image.fromarray(palm.garis_telapak(abu)).convert("RGB")


def buat_transform(jenis_input, untuk_latih):
    """Langkah yang dijalankan pada setiap gambar sebelum masuk model."""
    langkah = []

    if jenis_input == "otsu":
        langkah.append(transforms.Lambda(ke_garis_otsu))

    if untuk_latih:
        # Augmentasi: ubah sedikit secara acak supaya model tidak menghafal foto
        latar = 255 if jenis_input == "otsu" else 0  # warna pojok kosong setelah diputar
        langkah += [
            transforms.RandomRotation(10, fill=latar),
            transforms.RandomResizedCrop(128, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
        ]

    langkah += [transforms.ToTensor(), transforms.Normalize(RATA_IMAGENET, SIMPANGAN_IMAGENET)]

    return transforms.Compose(langkah)


def buat_model(nama, jumlah_class):
    """Model pretrained ImageNet; lapisan terakhir (1000 benda) diganti menjadi jumlah_class."""
    if nama == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, jumlah_class)
    elif nama == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, jumlah_class)
    else:
        raise ValueError(f"Model tidak dikenal: {nama}")

    return model


def hitung_akurasi(model, loader, perangkat):
    """Persentase gambar yang class-nya ditebak benar."""
    model.eval()  # mode uji: dropout dimatikan
    benar = total = 0

    with torch.no_grad():
        for gambar, label in loader:
            gambar, label = gambar.to(perangkat), label.to(perangkat)
            tebakan = model(gambar).argmax(dim=1)  # class dengan skor tertinggi

            benar += (tebakan == label).sum().item()
            total += len(label)

    return benar / total


def main():
    parser = argparse.ArgumentParser(description="Latih model pengenal telapak.")
    parser.add_argument("--model", choices=["resnet50", "vgg16"], required=True)
    parser.add_argument("--epoch", type=int, default=15)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--input", choices=["abu", "otsu"], default="abu")
    args = parser.parse_args()

    torch.manual_seed(42)  # supaya hasilnya bisa diulang
    perangkat = "cuda" if torch.cuda.is_available() else "cpu"
    nama = args.model if args.input == "abu" else f"{args.model}_otsu"

    # 1. Data: ImageFolder memakai nama folder sebagai label
    transform_latih = buat_transform(args.input, untuk_latih=True)
    transform_uji = buat_transform(args.input, untuk_latih=False)

    data_latih = datasets.ImageFolder(FOLDER_SPLIT / "latih", transform_latih)
    data_validasi = datasets.ImageFolder(FOLDER_SPLIT / "validasi", transform_uji)
    data_uji = datasets.ImageFolder(FOLDER_SPLIT / "uji", transform_uji)

    latih = DataLoader(data_latih, batch_size=args.batch, shuffle=True)
    validasi = DataLoader(data_validasi, batch_size=args.batch)
    uji = DataLoader(data_uji, batch_size=args.batch)

    jumlah_class = len(data_latih.classes)
    print(f"{nama} di {perangkat}: {jumlah_class} class, {len(data_latih)} foto latih")

    # 2. Model, loss (seberapa salah), optimizer (cara mengoreksi bobot)
    model = buat_model(args.model, jumlah_class).to(perangkat)
    fungsi_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    FOLDER_MODEL.mkdir(exist_ok=True)
    FOLDER_HASIL.mkdir(exist_ok=True)
    file_model = FOLDER_MODEL / f"{nama}.pt"
    riwayat = []
    terbaik = -1.0
    mulai = time.time()

    # 3. Training
    for epoch in range(1, args.epoch + 1):
        model.train()
        total_loss = 0.0

        for gambar, label in latih:  # satu batch
            gambar, label = gambar.to(perangkat), label.to(perangkat)

            skor = model(gambar)  # a. tebak
            loss = fungsi_loss(skor, label)  # b. hitung salah

            optimizer.zero_grad()
            loss.backward()  # c. cari arah koreksi tiap bobot (backpropagation)
            optimizer.step()  # d. koreksi bobot sedikit

            total_loss += loss.item() * len(label)

        akurasi_latih = hitung_akurasi(model, latih, perangkat)
        akurasi_validasi = hitung_akurasi(model, validasi, perangkat)
        baris = {
            "epoch": epoch,
            "loss": round(total_loss / len(data_latih), 4),
            "akurasi_latih": round(akurasi_latih, 4),
            "akurasi_validasi": round(akurasi_validasi, 4),
        }
        riwayat.append(baris)

        # Simpan hanya epoch dengan akurasi validasi terbaik (mencegah overfitting)
        disimpan = akurasi_validasi > terbaik
        if disimpan:
            terbaik = akurasi_validasi
            simpan = {
                "bobot": model.state_dict(),
                "class": data_latih.classes,
                "model": args.model,
                "input": args.input,
            }
            torch.save(simpan, file_model)

        print(
            f"epoch {epoch:2d}  loss {baris['loss']:.3f}  latih {100 * akurasi_latih:5.1f}%  "
            f"validasi {100 * akurasi_validasi:5.1f}%" + ("  <- disimpan" if disimpan else "")
        )

    waktu_latih = time.time() - mulai

    # 4. Uji model terbaik dengan data uji
    model.load_state_dict(torch.load(file_model, weights_only=True)["bobot"])
    akurasi_uji = hitung_akurasi(model, uji, perangkat)

    hasil = {
        "model": args.model,
        "input": args.input,
        "jumlah_class": jumlah_class,
        "akurasi_validasi_terbaik": round(terbaik, 4),
        "akurasi_uji": round(akurasi_uji, 4),
        "waktu_latih_detik": round(waktu_latih, 1),
        "jumlah_bobot": sum(p.numel() for p in model.parameters()),
        "ukuran_file_mb": round(file_model.stat().st_size / 1e6, 1),
    }
    print(f"\nAkurasi uji: {100 * akurasi_uji:.1f}%  (waktu latih {waktu_latih / 60:.1f} menit)")

    # 5. Simpan riwayat dan hasil
    with open(FOLDER_HASIL / f"{nama}_riwayat.csv", "w", newline="") as f:
        penulis = csv.DictWriter(f, fieldnames=list(riwayat[0]))
        penulis.writeheader()
        penulis.writerows(riwayat)

    with open(FOLDER_HASIL / f"{nama}_hasil.json", "w") as f:
        json.dump(hasil, f, indent=2)


if __name__ == "__main__":
    main()
