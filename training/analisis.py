"""Buat grafik analisis training dan pencocokan ke hasil/grafik/.

Butuh hasil latih.py (resnet50 dan vgg16) dan uji_pencocokan.py (ketiga model).

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\analisis.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # simpan ke file, tanpa membuka jendela

import matplotlib.pyplot as plt
import numpy as np

import uji_pencocokan as uji

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_HASIL = FOLDER_PROYEK / "hasil"
FOLDER_GRAFIK = FOLDER_HASIL / "grafik"

NAMA = {
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "gabungan": "Gabungan",
}
WARNA = {
    "resnet50": "#1d4ed8",
    "vgg16": "#ea580c",
    "gabungan": "#15803d",
}
MODEL_LATIH = ["resnet50", "vgg16"]
MODEL_COCOK = ["resnet50", "vgg16", "gabungan"]


# Membaca hasil/<model>_riwayat.csv (loss dan akurasi tiap epoch) menjadi array.
def baca_riwayat(nama):
    with open(FOLDER_HASIL / f"{nama}_riwayat.csv") as f:
        baris = list(csv.DictReader(f))

    return {kolom: np.array([float(b[kolom]) for b in baris]) for kolom in baris[0]}
    # baca_riwayat("resnet50"):
    #   {"epoch": [1, 2, ..., 15], "loss": [5.2119, 4.0541, ...],
    #    "akurasi_latih": [0.0894, ...], "akurasi_validasi": [0.0911, ...]}


# Membaca riwayat training sebelum early stopping (hasil/tanpa_early_stopping/) kalau ada.
def baca_riwayat_lama(nama):
    berkas = FOLDER_HASIL / "tanpa_early_stopping" / f"{nama}_riwayat.csv"

    if not berkas.exists():
        return None

    with open(berkas) as f:
        baris = list(csv.DictReader(f))

    return {kolom: np.array([float(b[kolom]) for b in baris]) for kolom in baris[0]}
    # Bentuknya sama dengan baca_riwayat(); None kalau folder pembanding tidak ada


# Membaca berkas JSON di folder hasil/.
def baca_json(nama_file):
    return json.loads((FOLDER_HASIL / nama_file).read_text())
    # baca_json("resnet50_hasil.json"): {"akurasi_uji": 0.9336, "epoch": ..., ...}


# Menyimpan satu grafik ke hasil/grafik/ lalu mencetak nama berkasnya.
def simpan(fig, nama_file):
    fig.tight_layout()
    fig.savefig(FOLDER_GRAFIK / nama_file, dpi=150)
    plt.close(fig)
    print(f"  {nama_file}")
    # Berkas hasil/grafik/01_loss.png tersimpan, layar menampilkan "  01_loss.png"


# Membuat grafik loss per epoch (ResNet50 dan VGG16).
def grafik_loss():
    fig, ax = plt.subplots(figsize=(8, 4.5))

    maks = 1

    for nama in MODEL_LATIH:
        r = baca_riwayat(nama)
        maks = max(maks, int(r["epoch"].max()))
        ax.plot(r["epoch"], r["loss"], marker="o", color=WARNA[nama], label=NAMA[nama])

    ax.set(title="Loss training per epoch", xlabel="Epoch", ylabel="Loss (makin kecil makin baik)")
    ax.set_xticks(range(1, maks + 1, 1 if maks <= 15 else 2))
    ax.grid(alpha=0.3)
    ax.legend()
    simpan(fig, "01_loss.png")
    # Gambar hasil/grafik/01_loss.png (dua garis loss yang turun lalu mendatar)


# Membuat grafik akurasi latih vs validasi per epoch, epoch yang disimpan dilingkari.
def grafik_akurasi_epoch():
    fig, semua_ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, nama in zip(semua_ax, MODEL_LATIH):
        r = baca_riwayat(nama)
        ax.plot(r["epoch"], 100 * r["akurasi_latih"], marker="o", color="#9ca3af", label="Latih")
        ax.plot(
            r["epoch"], 100 * r["akurasi_validasi"], marker="o", color=WARNA[nama], label="Validasi"
        )

        # Epoch yang disimpan = akurasi validasi tertinggi (yang pertama kalau seri)
        terbaik = int(np.argmax(r["akurasi_validasi"]))
        ax.scatter(
            r["epoch"][terbaik],
            100 * r["akurasi_validasi"][terbaik],
            s=180,
            facecolors="none",
            edgecolors="black",
            linewidths=2,
            zorder=3,
            label=f"Disimpan (epoch {int(r['epoch'][terbaik])})",
        )

        ax.set(title=NAMA[nama], xlabel="Epoch")
        ax.set_xticks(range(1, int(r["epoch"].max()) + 1, 2))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")

    semua_ax[0].set_ylabel("Akurasi (%)")
    fig.suptitle("Akurasi latih vs validasi per epoch")
    simpan(fig, "02_akurasi_per_epoch.png")
    # Gambar hasil/grafik/02_akurasi_per_epoch.png (lingkaran hitam di epoch 14)


# Membuat grafik early stopping: akurasi validasi per epoch, tanpa vs dengan early stopping.
def grafik_early_stopping():
    fig, semua_ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    for ax, nama in zip(semua_ax, MODEL_LATIH):
        baru = baca_riwayat(nama)
        hasil = baca_json(f"{nama}_hasil.json")
        lama = baca_riwayat_lama(nama)

        if lama is not None:
            ax.plot(
                lama["epoch"],
                100 * lama["akurasi_validasi"],
                color="#9ca3af",
                linestyle="--",
                marker="o",
                markersize=4,
                label="Sebelumnya: 15 epoch, tanpa early stopping",
            )

        ax.plot(
            baru["epoch"],
            100 * baru["akurasi_validasi"],
            marker="o",
            color=WARNA[nama],
            label=f"Dengan early stopping (sabar {hasil['sabar']})",
        )

        terbaik = int(np.argmax(baru["akurasi_validasi"]))
        ax.scatter(
            baru["epoch"][terbaik],
            100 * baru["akurasi_validasi"][terbaik],
            s=180,
            facecolors="none",
            edgecolors="black",
            linewidths=2,
            zorder=3,
            label=f"Disimpan (epoch {terbaik + 1})",
        )

        dijalankan = int(baru["epoch"].max())
        if hasil["berhenti_lebih_awal"]:
            ax.axvline(
                dijalankan,
                color="#dc2626",
                linestyle=":",
                linewidth=2,
                label=f"Berhenti di epoch {dijalankan} (batas {hasil['epoch_maksimal']})",
            )
            ax.axvspan(terbaik + 1, dijalankan, color="#dc2626", alpha=0.07)
        else:
            ax.text(
                0.02,
                0.04,
                f"Tidak berhenti lebih awal: {dijalankan} dari {hasil['epoch_maksimal']} epoch",
                transform=ax.transAxes,
                fontsize=9,
                color="#374151",
            )

        ax.set(xlabel="Epoch")
        ax.set_title(NAMA[nama])
        ax.set_xticks(range(1, max(dijalankan, 15) + 1, 2))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    semua_ax[0].set_ylabel("Akurasi validasi (%)")
    fig.suptitle("Early stopping: akurasi validasi per epoch")
    simpan(fig, "07_early_stopping.png")
    # Gambar hasil/grafik/07_early_stopping.png (garis abu-abu = training lama, berwarna = baru)


# Membuat grafik batang akurasi klasifikasi pada data uji (ResNet50 vs VGG16).
def grafik_akurasi_uji():
    nilai = [100 * baca_json(f"{nama}_hasil.json")["akurasi_uji"] for nama in MODEL_LATIH]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    batang = ax.bar(
        [NAMA[n] for n in MODEL_LATIH], nilai, color=[WARNA[n] for n in MODEL_LATIH], width=0.6
    )
    ax.bar_label(batang, labels=[f"{v:.1f}%" for v in nilai], padding=4)

    ax.set(title="Akurasi klasifikasi pada data uji (527 foto)", ylabel="Akurasi (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    simpan(fig, "03_akurasi_uji.png")
    # Gambar hasil/grafik/03_akurasi_uji.png (batang 93,4% dan 89,0%)


# Menghitung ulang jarak asli dan palsu pada data uji untuk tiga model (±2 menit).
def hitung_jarak_uji():
    """Jarak asli dan palsu data uji untuk setiap model, seperti di uji_pencocokan.py."""
    emb = {}
    for nama in ["resnet50", "vgg16"]:
        print(f"  menghitung embedding {nama}...")
        emb[nama] = {
            "latih": uji.embedding_folder("latih", nama, maks=uji.JUMLAH_DAFTAR),
            "uji": uji.embedding_folder("uji", nama),
        }

    # Gabungan = sambungan kedua embedding, masing-masing dikali 1/akar(2) (sama dengan model.py)
    emb["gabungan"] = {
        kelompok: {
            c: np.concatenate([emb["resnet50"][kelompok][c], emb["vgg16"][kelompok][c]], axis=1)
            / np.sqrt(2)
            for c in emb["resnet50"][kelompok]
        }
        for kelompok in ["latih", "uji"]
    }

    hasil = {}
    for nama in MODEL_COCOK:
        terdaftar = emb[nama]["latih"]
        asli, palsu = [], []

        for nama_class, scan in emb[nama]["uji"].items():
            sisi = nama_class.rsplit("_", 1)[1]
            sisi_sama = {n: e for n, e in terdaftar.items() if n.endswith("_" + sisi)}
            jarak, daftar = uji.jarak_ke_semua_tangan(scan, sisi_sama)
            kolom = daftar.index(nama_class)

            asli += list(jarak[:, kolom])
            palsu += list(np.delete(jarak, kolom, axis=1).ravel())

        hasil[nama] = (np.array(asli), np.array(palsu))

    return hasil
    # Jarak asli: 527 angka, jarak palsu: 55.335 angka per model:
    #   {"resnet50": (array asli, array palsu), "vgg16": (...), "gabungan": (...)}


# Membuat grafik sebaran jarak tangan sendiri vs orang lain, lengkap dengan garis batas.
def grafik_jarak(jarak):
    fig, semua_ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    tepi = np.linspace(0, 1.2, 61)

    for ax, nama in zip(semua_ax, MODEL_COCOK):
        asli, palsu = jarak[nama]
        batas = baca_json(f"pencocokan_{nama}.json")["batas_dari_validasi"]

        # Tinggi batang = proporsi dalam kelompoknya, supaya 527 dan 55.335 pasangan bisa dibandingkan
        ax.hist(
            palsu,
            bins=tepi,
            weights=np.full(len(palsu), 1 / len(palsu)),
            alpha=0.6,
            color="#6b7280",
            label="Orang lain",
        )
        ax.hist(
            asli,
            bins=tepi,
            weights=np.full(len(asli), 1 / len(asli)),
            alpha=0.7,
            color=WARNA[nama],
            label="Tangan sendiri",
        )
        ax.axvline(batas, color="black", linestyle="--", label=f"Batas {batas:.2f}")

        ax.set(title=NAMA[nama], xlabel="Jarak kosinus (0 = sama persis)")
        ax.grid(alpha=0.3)
        ax.legend()

    semua_ax[0].set_ylabel("Proporsi pasangan")
    fig.suptitle("Sebaran jarak pada data uji: tangan sendiri vs orang lain")
    simpan(fig, "05_sebaran_jarak.png")
    # Gambar hasil/grafik/05_sebaran_jarak.png (dua gunung jarak, satu garis batas)


# Membuat grafik FAR dan FRR untuk setiap batas jarak; titik hitam = EER.
def grafik_far_frr(jarak):
    fig, semua_ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    calon = np.linspace(0, 1, 1001)

    for ax, nama in zip(semua_ax, MODEL_COCOK):
        asli, palsu = jarak[nama]
        far = np.array([(palsu < b).mean() for b in calon]) * 100
        frr = np.array([(asli >= b).mean() for b in calon]) * 100

        i = int(np.argmin(np.abs(far - frr)))
        eer = (far[i] + frr[i]) / 2

        ax.plot(calon, far, color="#dc2626", label="FAR: orang lain diterima")
        ax.plot(calon, frr, color=WARNA[nama], label="FRR: pemilik ditolak")
        ax.scatter(calon[i], eer, color="black", zorder=3, label=f"EER {eer:.1f}%")

        ax.set(title=NAMA[nama], xlabel="Batas jarak", xlim=(0, 1))
        ax.grid(alpha=0.3)
        ax.legend()

    semua_ax[0].set_ylabel("Persen (%)")
    fig.suptitle("FAR dan FRR untuk setiap batas (data uji)")
    simpan(fig, "06_far_frr.png")
    # Gambar hasil/grafik/06_far_frr.png (EER 4,4% / 2,5% / 1,7%)


# Membuat grafik batang EER dan Rank-1 untuk tiga model dari hasil/pencocokan_*.json.
def grafik_pencocokan():
    data = {nama: baca_json(f"pencocokan_{nama}.json")["uji"] for nama in MODEL_COCOK}
    x = np.arange(len(MODEL_COCOK))

    fig, (ax_eer, ax_rank) = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, kunci, judul in [
        (ax_eer, "eer", "EER (makin kecil makin baik)"),
        (ax_rank, "rank1", "Rank-1 (makin besar makin baik)"),
    ]:
        nilai = [100 * data[n][kunci] for n in MODEL_COCOK]
        batang = ax.bar(x, nilai, color=[WARNA[n] for n in MODEL_COCOK], width=0.6)
        ax.bar_label(batang, labels=[f"{v:.1f}%" for v in nilai], padding=4)

        ax.set_xticks(x, [NAMA[n] for n in MODEL_COCOK])
        ax.set(title=judul, ylabel="Persen (%)")
        ax.set_ylim(0, max(nilai) * 1.2)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Hasil pencocokan pada data uji")
    simpan(fig, "04_pencocokan.png")
    # Gambar hasil/grafik/04_pencocokan.png (Gabungan: EER 1,7%, Rank-1 95,5%)


# Membuat ketujuh grafik di hasil/grafik/.
def main():
    FOLDER_GRAFIK.mkdir(parents=True, exist_ok=True)
    print(f"Grafik disimpan di {FOLDER_GRAFIK}")

    grafik_loss()
    grafik_akurasi_epoch()
    grafik_early_stopping()
    grafik_akurasi_uji()
    grafik_pencocokan()

    jarak = hitung_jarak_uji()
    grafik_jarak(jarak)
    grafik_far_frr(jarak)
    # Dicetak ke layar:
    #   Grafik disimpan di ...\hasil\grafik
    #     01_loss.png
    #     02_akurasi_per_epoch.png
    #     07_early_stopping.png
    #     03_akurasi_uji.png
    #     04_pencocokan.png
    #     menghitung embedding resnet50...
    #     menghitung embedding vgg16...
    #     05_sebaran_jarak.png
    #     06_far_frr.png


if __name__ == "__main__":
    main()
