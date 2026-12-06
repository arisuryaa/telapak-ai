"""bagi_dataset.py - bagi data/dataset menjadi data latih, validasi, dan uji.

Hanya orang yang kedua tangannya punya minimal MIN_FOTO foto yang dipakai, supaya setiap
class (orang + sisi tangan) bisa dibagi tiga.

Foto di satu folder diambil berturut-turut, jadi foto yang berdekatan hampir kembar. Supaya foto
uji tidak "bocor" ke data latih, pembagian mengikuti urutan pengambilan (nama file), bukan acak:
  foto-foto awal -> latih (±70%), berikutnya -> validasi (±15%), terakhir -> uji (±15%).

Hasil (bentuk yang langsung bisa dibaca PyTorch ImageFolder):
  data/split/latih/<class>/*.png
  data/split/validasi/<class>/*.png
  data/split/uji/<class>/*.png

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\bagi_dataset.py
"""

import shutil
from pathlib import Path

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_DATASET = FOLDER_PROYEK / "data" / "dataset"
FOLDER_SPLIT = FOLDER_PROYEK / "data" / "split"
MIN_FOTO = 8  # minimal foto per tangan
PORSI_VALIDASI = 0.15
PORSI_UJI = 0.15


def pilih_orang():
    """Orang yang tangan kanan DAN kirinya punya minimal MIN_FOTO foto."""
    jumlah = {f.name: len(list(f.iterdir())) for f in FOLDER_DATASET.iterdir()}
    orang = []
    for nama in jumlah:
        if nama.endswith("_kanan"):
            id_orang = nama.removesuffix("_kanan")
            kiri = f"{id_orang}_kiri"
            if jumlah[nama] >= MIN_FOTO and jumlah.get(kiri, 0) >= MIN_FOTO:
                orang.append(id_orang)
    return sorted(orang)


def bagi(foto):
    """Bagi daftar foto (urut nama) menjadi (latih, validasi, uji). Minimal 1 foto validasi dan uji."""
    n = len(foto)
    n_uji = max(1, round(n * PORSI_UJI))
    n_validasi = max(1, round(n * PORSI_VALIDASI))
    n_latih = n - n_validasi - n_uji
    return foto[:n_latih], foto[n_latih : n_latih + n_validasi], foto[n_latih + n_validasi :]


def main():
    if FOLDER_SPLIT.exists():
        shutil.rmtree(FOLDER_SPLIT)  # mulai dari kosong supaya hasilnya selalu sama
    orang = pilih_orang()
    total = {"latih": 0, "validasi": 0, "uji": 0}

    for id_orang in orang:
        for sisi in ("kanan", "kiri"):
            nama_class = f"{id_orang}_{sisi}"
            foto = sorted((FOLDER_DATASET / nama_class).iterdir())
            for kelompok, daftar in zip(("latih", "validasi", "uji"), bagi(foto)):
                tujuan = FOLDER_SPLIT / kelompok / nama_class
                tujuan.mkdir(parents=True, exist_ok=True)
                for f in daftar:
                    shutil.copy2(f, tujuan / f.name)
                total[kelompok] += len(daftar)

    semua = sum(total.values())
    print(f"{len(orang)} orang x 2 tangan = {2 * len(orang)} class, {semua} foto")
    for kelompok, n in total.items():
        print(f"  {kelompok:9s}: {n:5d} foto ({100 * n / semua:.0f}%)")
    print(f"Hasil di {FOLDER_SPLIT}")


if __name__ == "__main__":
    main()
