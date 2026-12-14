"""Membandingkan embedding scan dengan embedding yang tersimpan."""

import numpy as np


# Menghitung jarak kosinus dua embedding (0 = sama persis, makin besar makin berbeda).
def jarak_kosinus(a, b):
    """0 = sama persis, makin besar makin berbeda (maks. 2)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    kosinus = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    return float(1 - kosinus)
    # jarak_kosinus([1, 0], [1, 0])  ->  0.0    (sama persis)
    # jarak_kosinus([1, 0], [0, 1])  ->  1.0    (tidak berhubungan)


# Menghitung jarak embedding scan ke setiap tangan terdaftar (sampel terdekat dari 8), urut terkecil.
def hitung_jarak(embedding_scan, daftar_tangan):
    """Jarak ke setiap tangan, urut dari yang paling mirip."""
    hasil = []

    for t in daftar_tangan:
        # Satu tangan punya beberapa sampel; ambil yang paling mirip
        jarak_sampel = [jarak_kosinus(embedding_scan, sampel) for sampel in t["embedding"]]

        hasil.append(
            {
                "tangan_id": t["tangan_id"],
                "orang_id": t["orang_id"],
                "nama": t["nama"],
                "sisi": t["sisi"],
                "jarak": min(jarak_sampel),
            }
        )

    hasil.sort(key=lambda d: d["jarak"])

    return hasil
    # [{"tangan_id": 3, "orang_id": 7, "nama": "Ani",  "sisi": "kanan", "jarak": 0.115},
    #  {"tangan_id": 5, "orang_id": 9, "nama": "Budi", "sisi": "kanan", "jarak": 0.764}]
    # urut dari jarak terkecil (paling mirip); daftar kosong kalau belum ada tangan terdaftar
