"""Buat grafik analisis training dan pencocokan ke hasil/grafik/.

Butuh hasil latih.py (ketiga model, termasuk --input otsu) dan uji_pencocokan.py.

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\analisis.py
"""

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # simpan ke file, tanpa membuka jendela

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import uji_pencocokan as uji  # noqa: E402  (sekaligus menambahkan backend/ ke sys.path)

import palm  # noqa: E402

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_HASIL = FOLDER_PROYEK / "hasil"
FOLDER_GRAFIK = FOLDER_HASIL / "grafik"

NAMA = {
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "resnet50_otsu": "ResNet50 (input Otsu)",
    "gabungan": "Gabungan",
}
WARNA = {
    "resnet50": "#1d4ed8",
    "vgg16": "#ea580c",
    "resnet50_otsu": "#7c3aed",
    "gabungan": "#15803d",
}
MODEL_LATIH = ["resnet50", "vgg16", "resnet50_otsu"]
MODEL_COCOK = ["resnet50", "vgg16", "gabungan"]


def baca_riwayat(nama):
    with open(FOLDER_HASIL / f"{nama}_riwayat.csv") as f:
        baris = list(csv.DictReader(f))

    return {kolom: np.array([float(b[kolom]) for b in baris]) for kolom in baris[0]}


def baca_json(nama_file):
    return json.loads((FOLDER_HASIL / nama_file).read_text())


def simpan(fig, nama_file):
    fig.tight_layout()
    fig.savefig(FOLDER_GRAFIK / nama_file, dpi=150)
    plt.close(fig)
    print(f"  {nama_file}")


def grafik_loss():
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for nama in MODEL_LATIH:
        r = baca_riwayat(nama)
        ax.plot(r["epoch"], r["loss"], marker="o", color=WARNA[nama], label=NAMA[nama])

    ax.set(title="Loss training per epoch", xlabel="Epoch", ylabel="Loss (makin kecil makin baik)")
    ax.set_xticks(range(1, 16))
    ax.grid(alpha=0.3)
    ax.legend()
    simpan(fig, "01_loss.png")


def grafik_akurasi_epoch():
    fig, semua_ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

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
        ax.set_xticks(range(1, 16, 2))
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")

    semua_ax[0].set_ylabel("Akurasi (%)")
    fig.suptitle("Akurasi latih vs validasi per epoch")
    simpan(fig, "02_akurasi_per_epoch.png")


def grafik_akurasi_uji():
    nilai = [100 * baca_json(f"{nama}_hasil.json")["akurasi_uji"] for nama in MODEL_LATIH]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    batang = ax.bar(
        [NAMA[n] for n in MODEL_LATIH], nilai, color=[WARNA[n] for n in MODEL_LATIH], width=0.6
    )
    ax.bar_label(batang, labels=[f"{v:.1f}%" for v in nilai], padding=4)

    ax.set(title="Akurasi klasifikasi pada data uji (527 foto)", ylabel="Akurasi (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    simpan(fig, "03_akurasi_uji.png")


def grafik_otsu_contoh():
    # Satu ROI uji dari 5 class pertama
    folder = sorted((uji.FOLDER_SPLIT / "uji").iterdir())[:5]
    roi = [cv2.imread(str(sorted(f.iterdir())[0]), cv2.IMREAD_GRAYSCALE) for f in folder]

    fig, semua_ax = plt.subplots(2, len(roi), figsize=(2.4 * len(roi), 5.2))

    for kolom, (r, f) in enumerate(zip(roi, folder)):
        semua_ax[0, kolom].imshow(r, cmap="gray", vmin=0, vmax=255)
        semua_ax[0, kolom].set_title(f.name, fontsize=9)
        semua_ax[1, kolom].imshow(palm.garis_telapak(r), cmap="gray", vmin=0, vmax=255)

    for ax in semua_ax.ravel():
        ax.axis("off")

    semua_ax[0, 0].text(-12, 64, "ROI abu-abu\n(dipakai model)", ha="right", va="center")
    semua_ax[1, 0].text(-12, 64, "Garis Otsu\n(eksperimen)", ha="right", va="center")
    fig.suptitle("Contoh ROI dan hasil Otsu")
    simpan(fig, "04_contoh_otsu.png")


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
    simpan(fig, "07_pencocokan.png")


def main():
    FOLDER_GRAFIK.mkdir(parents=True, exist_ok=True)
    print(f"Grafik disimpan di {FOLDER_GRAFIK}")

    grafik_loss()
    grafik_akurasi_epoch()
    grafik_akurasi_uji()
    grafik_otsu_contoh()
    grafik_pencocokan()

    jarak = hitung_jarak_uji()
    grafik_jarak(jarak)
    grafik_far_frr(jarak)


if __name__ == "__main__":
    main()
