"""uji_pencocokan.py - ukur pencocokan embedding seperti di aplikasi, lalu pilih batas jarak.

Meniru aplikasi:
  - Daftar : setiap tangan (class) didaftarkan dengan 8 foto dari data latih.
  - Scan   : foto validasi/uji dibandingkan dengan tangan terdaftar yang SISINYA SAMA.
  - Jarak scan ke sebuah tangan = jarak kosinus ke sampelnya yang paling mirip.

Dari situ dihitung:
  - pasangan asli  : scan vs tangannya sendiri          -> harus di BAWAH batas
  - pasangan palsu : scan vs tangan orang lain          -> harus di ATAS batas
  - kiri vs kanan  : scan vs tangan lain orang yang sama (mis. kanan vs kiri si A)
  - EER            : tingkat kesalahan saat FAR (orang lain diterima) = FRR (pemilik ditolak)
  - rank-1         : persentase scan yang tangan terdekatnya memang tangan yang benar
Batas dipilih di titik EER pada data VALIDASI, lalu dipakai apa adanya pada data UJI.

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\uji_pencocokan.py --model resnet50
  .venv\\Scripts\\python training\\uji_pencocokan.py --model vgg16
Hasil: hasil/pencocokan_<model>.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_SPLIT = FOLDER_PROYEK / "data" / "split"
FOLDER_HASIL = FOLDER_PROYEK / "hasil"
JUMLAH_DAFTAR = 8  # sama dengan jumlah sampel saat mendaftar di aplikasi

sys.path.insert(0, str(FOLDER_PROYEK / "backend"))
import model  # noqa: E402


def embedding_folder(kelompok, nama_model, maks=None):
    """{class: matriks embedding [n, D]} untuk semua class di data/split/<kelompok>."""
    hasil = {}
    for folder in sorted((FOLDER_SPLIT / kelompok).iterdir()):
        foto = sorted(folder.iterdir())[:maks]
        roi = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in foto]
        hasil[folder.name] = np.array([model.buat_embedding(r, nama_model) for r in roi])
    return hasil


def jarak_ke_semua_tangan(scan, terdaftar):
    """Matriks jarak [jumlah scan, jumlah tangan]: jarak ke sampel terdekat tiap tangan."""
    nama = list(terdaftar)
    jarak = np.stack([1 - (scan @ terdaftar[n].T).max(axis=1) for n in nama], axis=1)
    return jarak, nama


def ukur(kelompok, terdaftar, nama_model):
    """Kumpulkan jarak asli, palsu, dan kiri-vs-kanan untuk foto scan di satu kelompok."""
    asli, palsu, sisi_lain, benar_rank1, total = [], [], [], 0, 0
    for nama_class, scan in embedding_folder(kelompok, nama_model).items():
        id_orang, sisi = nama_class.rsplit("_", 1)
        # Seperti aplikasi: scan hanya dibandingkan dengan tangan yang sisinya sama.
        sisi_sama = {n: e for n, e in terdaftar.items() if n.endswith("_" + sisi)}
        jarak, nama = jarak_ke_semua_tangan(scan, sisi_sama)
        kolom_benar = nama.index(nama_class)
        asli += list(jarak[:, kolom_benar])
        palsu += list(np.delete(jarak, kolom_benar, axis=1).ravel())
        benar_rank1 += int((jarak.argmin(axis=1) == kolom_benar).sum())
        total += len(scan)
        sisi_lawan = f"{id_orang}_{'kiri' if sisi == 'kanan' else 'kanan'}"
        if sisi_lawan in terdaftar:
            sisi_lain += list(1 - (scan @ terdaftar[sisi_lawan].T).max(axis=1))
    return np.array(asli), np.array(palsu), np.array(sisi_lain), benar_rank1 / total


def eer(asli, palsu):
    """Coba batas 0.000 sampai 1.000, ambil yang FAR dan FRR-nya paling dekat. Kembalikan (eer, batas)."""
    calon = []
    for batas in np.linspace(0, 1, 1001):
        far = (palsu < batas).mean()  # orang lain diterima
        frr = (asli >= batas).mean()  # pemilik ditolak
        calon.append((abs(far - frr), (far + frr) / 2, float(batas)))
    _, nilai_eer, batas = min(calon)
    return float(nilai_eer), batas


def ringkas(asli, palsu, sisi_lain, rank1, batas):
    return {
        "rank1": round(rank1, 4),
        "far_pada_batas": round(float((palsu < batas).mean()), 4),
        "frr_pada_batas": round(float((asli >= batas).mean()), 4),
        "jarak_asli_rata": round(float(asli.mean()), 3),
        "jarak_palsu_rata": round(float(palsu.mean()), 3),
        "jarak_kiri_vs_kanan_rata": round(float(sisi_lain.mean()), 3),
        "kiri_vs_kanan_lolos_batas": round(float((sisi_lain < batas).mean()), 4),
        "jumlah_pasangan_asli": int(len(asli)),
        "jumlah_pasangan_palsu": int(len(palsu)),
    }


def main():
    parser = argparse.ArgumentParser(description="Ukur pencocokan embedding.")
    parser.add_argument("--model", choices=model.SEMUA_MODEL, default="resnet50")
    nama = parser.parse_args().model
    print(f"Model: {nama}. Menghitung embedding...")
    terdaftar = embedding_folder("latih", nama, maks=JUMLAH_DAFTAR)

    asli_v, palsu_v, lain_v, rank1_v = ukur("validasi", terdaftar, nama)
    eer_v, batas = eer(asli_v, palsu_v)
    asli_u, palsu_u, lain_u, rank1_u = ukur("uji", terdaftar, nama)
    eer_u, _ = eer(asli_u, palsu_u)

    hasil = {
        "model": nama,
        "batas_dari_validasi": round(batas, 3),
        "validasi": {"eer": round(eer_v, 4), **ringkas(asli_v, palsu_v, lain_v, rank1_v, batas)},
        "uji": {"eer": round(eer_u, 4), **ringkas(asli_u, palsu_u, lain_u, rank1_u, batas)},
    }
    FOLDER_HASIL.mkdir(exist_ok=True)
    with open(FOLDER_HASIL / f"pencocokan_{nama}.json", "w") as f:
        json.dump(hasil, f, indent=2)
    print(json.dumps(hasil, indent=2))


if __name__ == "__main__":
    main()
