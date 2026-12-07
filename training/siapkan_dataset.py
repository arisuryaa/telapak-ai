"""Susun 11k Hands menjadi satu folder per class: data/dataset/<id>_<kanan|kiri>/*.png

Isinya ROI 128x128 abu-abu, dipotong dengan fungsi yang sama dengan aplikasi (backend/palm.py).

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\siapkan_dataset.py
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FOLDER_PROYEK / "backend"))  # supaya bisa import kode backend

import numpy as np  # noqa: E402

import palm  # noqa: E402
from validation import (  # noqa: E402
    PASANGAN_JARI,
    RASIO_JARI,
    cek_kualitas_roi,
    ke_piksel,
    menghadap_kamera,
    sisi_dari_label,
)

FILE_LABEL = FOLDER_PROYEK / "data" / "11k" / "HandInfo.csv"
FOLDER_FOTO = FOLDER_PROYEK / "data" / "11k" / "Hands"
FOLDER_HASIL = FOLDER_PROYEK / "data" / "dataset"
SISI = {"palmar right": "kanan", "palmar left": "kiri"}  # punggung tangan (dorsal) tidak dipakai


def baca_label():
    """Baris CSV foto telapak saja: [{id, sisi, foto}, ...]."""
    with open(FILE_LABEL, encoding="utf-8") as f:
        baris = list(csv.DictReader(f))

    return [
        {"id": b["id"], "sisi": SISI[b["aspectOfHand"]], "foto": b["imageName"]}
        for b in baris
        if b["aspectOfHand"] in SISI
    ]


def empat_jari_lurus(titik, lebar, tinggi):
    """Seperti jari_terbuka di aplikasi, tetapi jempol tidak dicek.

    Banyak foto 11k Hands jempolnya rapat walau telapaknya utuh.
    """
    pergelangan = ke_piksel(titik, 0, lebar, tinggi)

    for ujung, ruas in PASANGAN_JARI:
        jarak_ujung = np.linalg.norm(ke_piksel(titik, ujung, lebar, tinggi) - pergelangan)
        jarak_ruas = np.linalg.norm(ke_piksel(titik, ruas, lebar, tinggi) - pergelangan)

        if jarak_ujung <= RASIO_JARI * jarak_ruas:
            return False

    return True


def proses(label):
    """Potong ROI satu foto. Kembalikan (roi, alasan_gagal, sisi_menurut_mediapipe)."""
    foto = cv2.imread(str(FOLDER_FOTO / label["foto"]))
    if foto is None:
        return None, "foto tidak bisa dibaca", None

    deteksi = palm.deteksi_tangan(foto)
    if deteksi is None:
        return None, "tangan tidak terdeteksi", None

    titik, label_mediapipe = deteksi
    sisi_mediapipe = sisi_dari_label(label_mediapipe)
    tinggi, lebar = foto.shape[:2]

    if not empat_jari_lurus(titik, lebar, tinggi):
        return None, "jari menekuk", sisi_mediapipe

    # Gagal di sini = punggung tangan, atau label kanan/kiri di CSV salah
    if not menghadap_kamera(titik, label["sisi"], lebar, tinggi):
        return None, "label kanan/kiri tidak cocok", sisi_mediapipe

    roi = palm.potong_roi(foto, titik)
    if roi is None:
        return None, "kotak telapak keluar foto", sisi_mediapipe

    alasan = cek_kualitas_roi(roi["roi"])
    if alasan:
        return None, alasan, sisi_mediapipe

    return roi["roi"], None, sisi_mediapipe


def main():
    semua = baca_label()
    print(f"{len(semua)} foto telapak di CSV")

    gagal = Counter()
    per_class = Counter()
    cocok = tidak_cocok = 0

    for i, label in enumerate(semua, start=1):
        roi, alasan, sisi_mediapipe = proses(label)

        # Bandingkan label kanan/kiri CSV dengan tebakan MediaPipe
        if sisi_mediapipe is not None:
            if sisi_mediapipe == label["sisi"]:
                cocok += 1
            else:
                tidak_cocok += 1

        if roi is None:
            gagal[alasan] += 1
        else:
            nama_class = f"{label['id']}_{label['sisi']}"
            folder = FOLDER_HASIL / nama_class
            folder.mkdir(parents=True, exist_ok=True)

            cv2.imwrite(str(folder / (Path(label["foto"]).stem + ".png")), roi)
            per_class[nama_class] += 1

        if i % 500 == 0:
            print(f"  {i}/{len(semua)} foto diproses")

    berhasil = sum(per_class.values())
    print(f"\nBerhasil: {berhasil} dari {len(semua)} foto ({100 * berhasil / len(semua):.1f}%)")
    print("Gagal:", dict(gagal))

    if cocok + tidak_cocok:
        persen = 100 * cocok / (cocok + tidak_cocok)
        print(
            f"Label kanan/kiri CSV cocok dengan MediaPipe: {cocok}/{cocok + tidak_cocok} ({persen:.1f}%)"
        )

    print(f"Jumlah class (folder): {len(per_class)}")
    for minimal in (5, 8, 10):
        jumlah = sum(1 for n in per_class.values() if n >= minimal)
        print(f"  class dengan minimal {minimal} foto: {jumlah}")


if __name__ == "__main__":
    main()
