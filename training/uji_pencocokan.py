"""Ukur pencocokan embedding seperti di aplikasi, lalu pilih batas jarak.

Daftar: tiap class didaftarkan dengan 8 foto latih. Scan: foto validasi/uji dibandingkan dengan
tangan terdaftar yang sisinya sama. Batas dipilih di titik EER data validasi, lalu dipakai pada
data uji.

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\uji_pencocokan.py --model resnet50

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
import model


# Mengubah foto di satu folder (latih/validasi/uji) menjadi embedding, per kelas.
def embedding_folder(kelompok, nama_model, maks=None):
    """{class: matriks embedding [n, D]} untuk data/split/<kelompok>."""
    hasil = {}

    for folder in sorted((FOLDER_SPLIT / kelompok).iterdir()):
        foto = sorted(folder.iterdir())[:maks]
        roi = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in foto]
        hasil[folder.name] = np.array([model.buat_embedding(r, nama_model) for r in roi])

    return hasil
    # embedding_folder("latih", "resnet50", maks=8) menghasilkan (212 kelas):
    #   {"0000023_kanan": array berbentuk (8, 2048),
    #    "0000023_kiri":  array berbentuk (8, 2048), ...}


# Menghitung jarak setiap foto scan ke setiap tangan terdaftar
# (per tangan diambil sampel yang paling dekat).
def jarak_ke_semua_tangan(scan, terdaftar):
    """Matriks jarak [scan, tangan]: jarak ke sampel terdekat tiap tangan."""
    nama = list(terdaftar)
    # Embedding panjangnya 1, jadi kosinus = perkalian titik (@)
    jarak = np.stack([1 - (scan @ terdaftar[n].T).max(axis=1) for n in nama], axis=1)

    return jarak, nama
    # 2 foto scan, 2 tangan terdaftar (baris = foto scan, kolom = tangan):
    #   jarak = [[0.0, 1.0],
    #            [1.0, 0.0]]
    #   nama  = ["A_kanan", "B_kanan"]


# Men-scan semua foto satu kelompok (validasi/uji), lalu mengumpulkan jarak ASLI
# (ke tangan sendiri) dan jarak PALSU (ke tangan orang lain).
def ukur(kelompok, terdaftar, nama_model):
    """Jarak asli (tangan sendiri), palsu (orang lain), dan kiri-vs-kanan orang yang sama."""
    asli, palsu, sisi_lain, benar_rank1, total = [], [], [], 0, 0

    for nama_class, scan in embedding_folder(kelompok, nama_model).items():
        id_orang, sisi = nama_class.rsplit("_", 1)

        # Seperti aplikasi: hanya dibandingkan dengan sisi yang sama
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
    # Untuk "uji", model Gabungan:
    #   asli      = 527 angka jarak (rata-rata 0.109)
    #   palsu     = 55.335 angka jarak (rata-rata 0.658)
    #   sisi_lain = jarak tangan kiri vs kanan orang yang sama (rata-rata 0.683)
    #   rank1     = 0.9545  (95,45% scan: tangan terdekatnya memang benar)


# Mencari batas jarak yang membuat FAR sama dengan FRR (titik EER).
def eer(asli, palsu):
    """Cari batas 0..1 yang FAR-nya paling dekat dengan FRR. Kembalikan (eer, batas)."""
    calon = []

    for batas in np.linspace(0, 1, 1001):
        far = (palsu < batas).mean()  # orang lain diterima
        frr = (asli >= batas).mean()  # pemilik ditolak
        calon.append((abs(far - frr), (far + frr) / 2, float(batas)))

    _, nilai_eer, batas = min(calon)

    return float(nilai_eer), batas
    # Gabungan, data validasi: (0.0076, 0.391)
    #   artinya EER 0,76% tercapai pada batas jarak 0,391


# Merangkum jarak asli/palsu menjadi angka-angka hasil (FAR, FRR, rata-rata, dll).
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
    # Gabungan, data uji:
    #   {"rank1": 0.9545, "far_pada_batas": 0.0097, "frr_pada_batas": 0.0228,
    #    "jarak_asli_rata": 0.109, "jarak_palsu_rata": 0.658,
    #    "jarak_kiri_vs_kanan_rata": 0.683, "kiri_vs_kanan_lolos_batas": 0.0,
    #    "jumlah_pasangan_asli": 527, "jumlah_pasangan_palsu": 55335}


# Meniru aplikasi. "Mendaftarkan" 8 foto latih per tangan, men-scan foto validasi untuk
# memilih batas, lalu men-scan foto uji untuk nilai akhir. Hasilnya disimpan ke file JSON.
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
    # Model Gabungan: file hasil/pencocokan_gabungan.json, isinya
    #   {"model": "gabungan", "batas_dari_validasi": 0.391,
    #    "validasi": {"eer": 0.0076, "rank1": 0.9886, ...},
    #    "uji":      {"eer": 0.0173, "rank1": 0.9545, ...}}


if __name__ == "__main__":
    main()
