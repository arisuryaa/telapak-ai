"""Latih ResNet50 atau VGG16 untuk menebak class (orang + sisi tangan) dari ROI telapak.

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\latih.py --model resnet50
  .venv\\Scripts\\python training\\latih.py --model vgg16

Early stopping: training berhenti kalau akurasi validasi tidak naik selama --sabar epoch berturut-turut
(bawaan 5). Pakai --sabar 0 untuk mematikannya (selalu latih penuh sampai --epoch).

Hasil: model/<nama>.pt, hasil/<nama>_riwayat.csv, hasil/<nama>_hasil.json
"""

import argparse  # baca pilihan dari terminal (--model, --epoch)
import csv  # tulis berkas CSV
import json  # tulis berkas JSON
import time  # ukur waktu latih
from pathlib import Path  # kelola alamat folder

import torch  # PyTorch: tensor, GPU, alat training
from torch import nn  # nn = neural network: lapisan dan loss
from torch.utils.data import DataLoader  # membawa foto per batch
from torchvision import datasets, models, transforms  # baca foto, model jadi, pengolah gambar

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_SPLIT = FOLDER_PROYEK / "data" / "split"
FOLDER_MODEL = FOLDER_PROYEK / "model"
FOLDER_HASIL = FOLDER_PROYEK / "hasil"

# Normalisasi yang dipakai saat model dilatih dengan ImageNet
RATA_IMAGENET = [0.485, 0.456, 0.406]  # rata-rata merah, hijau, biru di ImageNet
SIMPANGAN_IMAGENET = [0.229, 0.224, 0.225]  # sebaran merah, hijau, biru di ImageNet


# Menyusun langkah pengolahan gambar sebelum masuk model (+ augmentasi untuk data latih).
def buat_transform(untuk_latih):
    """Langkah yang dijalankan pada setiap gambar sebelum masuk model."""
    langkah = []

    if untuk_latih:
        # Augmentasi: ubah sedikit secara acak supaya model tidak menghafal foto
        langkah += [
            transforms.RandomRotation(10),  # putar acak 10 derajat ke kiri/kanan
            # potong acak 85-100% lalu kembalikan ke 128x128
            transforms.RandomResizedCrop(128, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            # ubah kecerahan dan kontras acak 30%
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
        ]

    # ToTensor: foto jadi tensor 0-1. Normalize: (nilai - rata) / simpangan
    langkah += [transforms.ToTensor(), transforms.Normalize(RATA_IMAGENET, SIMPANGAN_IMAGENET)]

    return transforms.Compose(langkah)
    # Urutan langkah pada setiap foto:
    #   untuk_latih=True  -> RandomRotation, RandomResizedCrop, ColorJitter, ToTensor, Normalize
    #   untuk_latih=False -> ToTensor, Normalize   (validasi dan uji tanpa augmentasi)


# Membuat ResNet50/VGG16 pretrained ImageNet, lalu mengganti lapisan terakhirnya
# menjadi jumlah_class keluaran (212 kelas telapak).
def buat_model(nama, jumlah_class):
    """Model pretrained ImageNet; lapisan terakhir (1000 benda) diganti menjadi jumlah_class."""
    if nama == "resnet50":
        # weights = bobot hasil latihan ImageNet (pretrained)
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # fc = lapisan terakhir. Diganti: 2048 masukan -> jumlah_class keluaran
        model.fc = nn.Linear(model.fc.in_features, jumlah_class)
    elif nama == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        # VGG16: lapisan terakhir = classifier[6] (hitungan mulai dari 0)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, jumlah_class)
    else:
        raise ValueError(f"Model tidak dikenal: {nama}")

    return model
    # buat_model("resnet50", 212): ResNet50 yang lapisan terakhirnya
    #   Linear(in_features=2048, out_features=212)


# Menghitung persentase foto yang kelasnya ditebak benar oleh model.
def hitung_akurasi(model, loader, perangkat):
    """Persentase gambar yang class-nya ditebak benar."""
    model.eval()  # mode uji: dropout dimatikan
    benar = total = 0

    with torch.no_grad():  # tidak menghitung arah koreksi, hanya menilai
        for gambar, label in loader:
            # .to(perangkat): kirim ke GPU/CPU
            gambar, label = gambar.to(perangkat), label.to(perangkat)
            tebakan = model(gambar).argmax(dim=1)  # class dengan skor tertinggi

            benar += (tebakan == label).sum().item()  # hitung tebakan yang sama dengan label
            total += len(label)

    return benar / total
    # 0.9336  (artinya 93,36% foto ditebak benar, contoh ResNet50 pada data uji)


# Early stopping: True kalau akurasi validasi tidak naik selama `sabar` epoch terakhir.
def harus_berhenti(akurasi_validasi, sabar):
    """Berhenti kalau `sabar` epoch terakhir tidak ada yang melampaui epoch terbaik sebelumnya."""
    if sabar <= 0 or len(akurasi_validasi) <= sabar:
        return False

    terbaik_sebelumnya = max(akurasi_validasi[:-sabar])

    return max(akurasi_validasi[-sabar:]) <= terbaik_sebelumnya
    # harus_berhenti([0.90, 0.95, 0.94, 0.93, 0.95], sabar=3)  -> True  (3 epoch terakhir tidak > 0.95)
    # harus_berhenti([0.90, 0.95, 0.94, 0.93, 0.96], sabar=3)  -> False (epoch terakhir naik)
    # harus_berhenti([0.90, 0.95], sabar=3)                    -> False (belum cukup epoch)
    # harus_berhenti([0.90, 0.95, 0.94, 0.93], sabar=0)        -> False (early stopping mati)


# Melatih model (maksimal --epoch epoch, bisa berhenti lebih awal), menyimpan epoch terbaik,
# lalu menguji dengan data uji.
def main():
    # pilihan dari terminal, mis. python latih.py --model resnet50
    parser = argparse.ArgumentParser(description="Latih model pengenal telapak.")
    parser.add_argument("--model", choices=["resnet50", "vgg16"], required=True)
    parser.add_argument("--epoch", type=int, default=15, help="jumlah epoch maksimal")
    parser.add_argument(
        "--sabar",
        type=int,
        default=5,
        help="early stopping: berhenti kalau validasi tidak naik sekian epoch berturut-turut (0 = mati)",
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    args = parser.parse_args()

    torch.manual_seed(42)  # supaya hasilnya bisa diulang
    perangkat = "cuda" if torch.cuda.is_available() else "cpu"  # cuda = GPU NVIDIA
    nama = args.model

    # 1. Data: ImageFolder memakai nama folder sebagai label
    transform_latih = buat_transform(untuk_latih=True)
    transform_uji = buat_transform(untuk_latih=False)

    data_latih = datasets.ImageFolder(FOLDER_SPLIT / "latih", transform_latih)
    data_validasi = datasets.ImageFolder(FOLDER_SPLIT / "validasi", transform_uji)
    data_uji = datasets.ImageFolder(FOLDER_SPLIT / "uji", transform_uji)

    latih = DataLoader(data_latih, batch_size=args.batch, shuffle=True)  # per batch, diacak
    validasi = DataLoader(data_validasi, batch_size=args.batch)
    uji = DataLoader(data_uji, batch_size=args.batch)

    jumlah_class = len(data_latih.classes)
    print(f"{nama} di {perangkat}: {jumlah_class} class, {len(data_latih)} foto latih")

    # 2. Model, loss (seberapa salah), optimizer (cara mengoreksi bobot)
    model = buat_model(args.model, jumlah_class).to(perangkat)  # .to = pindah ke GPU
    fungsi_loss = nn.CrossEntropyLoss()  # pengukur seberapa salah tebakan
    # AdamW = penggeser bobot. lr = besar langkah geser. weight_decay = cegah bobot terlalu besar
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    FOLDER_MODEL.mkdir(exist_ok=True)
    FOLDER_HASIL.mkdir(exist_ok=True)
    file_model = FOLDER_MODEL / f"{nama}.pt"
    riwayat = []
    validasi_per_epoch = []  # akurasi validasi tiap epoch, bahan early stopping
    terbaik = -1.0
    epoch_terbaik = 0
    berhenti_awal = False
    mulai = time.time()

    # 3. Training
    for epoch in range(1, args.epoch + 1):
        model.train()  # mode belajar
        total_loss = 0.0

        for gambar, label in latih:  # satu batch
            gambar, label = gambar.to(perangkat), label.to(perangkat)

            skor = model(gambar)  # a. tebak
            loss = fungsi_loss(skor, label)  # b. hitung salah

            optimizer.zero_grad()  # kosongkan koreksi batch sebelumnya
            loss.backward()  # c. cari arah koreksi tiap bobot (backpropagation)
            optimizer.step()  # d. koreksi bobot sedikit

            total_loss += loss.item() * len(label)  # .item() = ambil angkanya saja

        # dihitung sekali per epoch, setelah semua batch selesai
        akurasi_latih = hitung_akurasi(model, latih, perangkat)
        akurasi_validasi = hitung_akurasi(model, validasi, perangkat)
        baris = {
            "epoch": epoch,
            "loss": round(total_loss / len(data_latih), 4),
            "akurasi_latih": round(akurasi_latih, 4),
            "akurasi_validasi": round(akurasi_validasi, 4),
        }
        riwayat.append(baris)
        validasi_per_epoch.append(akurasi_validasi)

        # Simpan hanya epoch dengan akurasi validasi terbaik (mencegah overfitting)
        disimpan = akurasi_validasi > terbaik
        if disimpan:
            terbaik = akurasi_validasi
            epoch_terbaik = epoch
            simpan = {
                "bobot": model.state_dict(),  # state_dict = semua bobot model
                "class": data_latih.classes,
                "model": args.model,
            }
            torch.save(simpan, file_model)  # tulis ke berkas .pt

        print(
            f"epoch {epoch:2d}  loss {baris['loss']:.3f}  latih {100 * akurasi_latih:5.1f}%  "
            f"validasi {100 * akurasi_validasi:5.1f}%" + ("  <- disimpan" if disimpan else "")
        )

        # Early stopping: validasi sudah lama tidak naik, jadi sisa epoch tidak perlu dijalankan
        if harus_berhenti(validasi_per_epoch, args.sabar):
            berhenti_awal = True
            print(
                f"Early stopping: validasi tidak naik selama {args.sabar} epoch, "
                f"berhenti di epoch {epoch} (terbaik epoch {epoch_terbaik})."
            )
            break

    waktu_latih = time.time() - mulai

    # 4. Uji model terbaik dengan data uji
    # muat bobot epoch terbaik dari berkas .pt
    model.load_state_dict(torch.load(file_model, weights_only=True)["bobot"])
    akurasi_uji = hitung_akurasi(model, uji, perangkat)

    hasil = {
        "model": args.model,
        "jumlah_class": jumlah_class,
        "akurasi_validasi_terbaik": round(terbaik, 4),
        "akurasi_uji": round(akurasi_uji, 4),
        "waktu_latih_detik": round(waktu_latih, 1),
        "epoch_maksimal": args.epoch,
        "epoch_dijalankan": len(riwayat),
        "epoch_terbaik": epoch_terbaik,
        "sabar": args.sabar,
        "berhenti_lebih_awal": berhenti_awal,
        "jumlah_bobot": sum(p.numel() for p in model.parameters()),  # numel = jumlah angka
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
    # Untuk ResNet50, dicetak ke layar:
    #   resnet50 di cuda: 212 class, 2415 foto latih
    #   epoch  1  loss 5.212  latih   8.9%  validasi   9.1%  <- disimpan
    #   ...
    #   epoch 14  loss 0.014  latih  99.8%  validasi  98.3%  <- disimpan
    #   epoch 15  loss 0.014  latih  99.8%  validasi  97.9%
    #
    #   Akurasi uji: 93.4%  (waktu latih 7.5 menit)
    # File yang dihasilkan: model/resnet50.pt, hasil/resnet50_riwayat.csv, hasil/resnet50_hasil.json


if __name__ == "__main__":
    main()
