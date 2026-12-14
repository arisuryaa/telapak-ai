"""Bagi data/dataset menjadi latih (±70%), validasi (±15%), dan uji (±15%).

Hasil: data/split/<latih|validasi|uji>/<class>/*.png (bisa langsung dibaca ImageFolder).

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\bagi_dataset.py
"""

import shutil
from pathlib import Path

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_DATASET = FOLDER_PROYEK / "data" / "dataset"
FOLDER_SPLIT = FOLDER_PROYEK / "data" / "split"
MIN_FOTO = 8  # minimal foto per tangan, supaya bisa dibagi tiga
PORSI_VALIDASI = 0.15
PORSI_UJI = 0.15


# Memilih orang yang tangan kanan DAN kirinya masing-masing punya minimal 8 foto.
def pilih_orang():
    """Orang yang tangan kanan DAN kirinya punya minimal MIN_FOTO foto."""
    jumlah = {f.name: len(list(f.iterdir())) for f in FOLDER_DATASET.iterdir()}
    orang = []

    for nama in jumlah:
        if not nama.endswith("_kanan"):
            continue

        id_orang = nama.removesuffix("_kanan")
        kiri = f"{id_orang}_kiri"

        if jumlah[nama] >= MIN_FOTO and jumlah.get(kiri, 0) >= MIN_FOTO:
            orang.append(id_orang)

    return sorted(orang)
    # 106 id orang, urut: ['0000023', '0000025', '0000055', ...]


# Membagi foto SATU kelas menjadi 3 bagian berurutan (latih, validasi, uji).
def bagi(foto):
    """Bagi foto (urut nama) menjadi (latih, validasi, uji).

    Tidak diacak: foto berurutan hampir kembar, jadi foto terakhir dipakai untuk uji supaya tidak
    bocor ke data latih.
    """
    n = len(foto)
    n_uji = max(1, round(n * PORSI_UJI))
    n_validasi = max(1, round(n * PORSI_VALIDASI))
    n_latih = n - n_validasi - n_uji

    return foto[:n_latih], foto[n_latih : n_latih + n_validasi], foto[n_latih + n_validasi :]
    # Untuk 10 foto (foto01.png ... foto10.png):
    #   latih    = foto01 sampai foto06  (6 foto)
    #   validasi = foto07, foto08        (2 foto)
    #   uji      = foto09, foto10        (2 foto)


# Menjalankan pilih_orang() dan bagi(), lalu MENYALIN foto ke data/split/.
def main():
    if FOLDER_SPLIT.exists():
        shutil.rmtree(FOLDER_SPLIT)  # mulai dari kosong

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
    # Dicetak ke layar:
    #   106 orang x 2 tangan = 212 class, 3469 foto
    #     latih    :  2415 foto (70%)
    #     validasi :   527 foto (15%)
    #     uji      :   527 foto (15%)
    #   Hasil di ...\data\split


if __name__ == "__main__":
    main()
