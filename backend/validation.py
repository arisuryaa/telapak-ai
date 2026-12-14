"""Aturan tangan yang dicek server. Aturan yang sama ada di frontend/src/lib/validation.js."""

import cv2
import numpy as np

from palm import ke_piksel, pertegas_kontras

RASIO_JARI = 1.1  # ujung jari harus lebih jauh dari pergelangan daripada ruas tengah
RASIO_JEMPOL = 0.7  # jarak jempol ke pangkal telunjuk, relatif ke lebar telapak
TERANG_MIN = 40  # rata-rata kecerahan ROI (0..255)
PUTIH_MAKS = 0.4  # maks. 40% ROI putih total
TAJAM_MIN = 20.0  # variansi Laplacian setelah CLAHE

# (ujung jari, ruas tengah): telunjuk, tengah, manis, kelingking
PASANGAN_JARI = [(8, 6), (12, 10), (16, 14), (20, 18)]


# Mengubah label MediaPipe ("Left"/"Right") menjadi "kanan"/"kiri".
def sisi_dari_label(label):
    """Label MediaPipe -> "kanan"/"kiri".

    MediaPipe mengira foto dicerminkan seperti kamera selfie, jadi tangan kanan dilaporkan "Left".
    """
    return "kanan" if label == "Left" else "kiri"
    # "Left" -> "kanan"   dan   "Right" -> "kiri"   (MediaPipe Python mengira foto dicerminkan)


# Mengecek apakah kelima jari terbuka lurus (ujung jari lebih jauh dari ruas tengah, jempol tidak rapat).
def jari_terbuka(titik, lebar, tinggi):
    """True kalau kelima jari terbuka."""
    pergelangan = ke_piksel(titik, 0, lebar, tinggi)

    for ujung, ruas in PASANGAN_JARI:
        jarak_ujung = np.linalg.norm(ke_piksel(titik, ujung, lebar, tinggi) - pergelangan)
        jarak_ruas = np.linalg.norm(ke_piksel(titik, ruas, lebar, tinggi) - pergelangan)

        if jarak_ujung <= RASIO_JARI * jarak_ruas:
            return False

    jempol = np.linalg.norm(ke_piksel(titik, 4, lebar, tinggi) - ke_piksel(titik, 5, lebar, tinggi))
    lebar_telapak = np.linalg.norm(
        ke_piksel(titik, 5, lebar, tinggi) - ke_piksel(titik, 17, lebar, tinggi)
    )

    return jempol > RASIO_JEMPOL * lebar_telapak
    # True (kelima jari terbuka)  atau  False (ada jari yang menekuk, atau jempol rapat)


# Mengecek apakah yang menghadap kamera adalah telapak (bukan punggung tangan) lewat perkalian silang.
def menghadap_kamera(titik, sisi, lebar, tinggi):
    """True kalau telapak (bukan punggung tangan) yang menghadap kamera.

    Tanda perkalian silang pergelangan->telunjuk dan pergelangan->kelingking berbeda untuk telapak
    dan punggung, dan terbalik untuk tangan kiri.
    """
    p0 = ke_piksel(titik, 0, lebar, tinggi)
    a = ke_piksel(titik, 5, lebar, tinggi) - p0
    b = ke_piksel(titik, 17, lebar, tinggi) - p0
    silang = a[0] * b[1] - a[1] * b[0]

    return silang < 0 if sisi == "kanan" else silang > 0
    # True (telapak menghadap kamera)  atau  False (punggung tangan)


# Menolak ROI yang terlalu gelap, terlalu terang, atau buram, dan mengembalikan alasan penolakannya.
def cek_kualitas_roi(roi):
    """None kalau ROI bisa dipakai, atau alasan penolakannya."""
    if roi.mean() < TERANG_MIN:
        return "Foto terlalu gelap, tambah cahaya"

    if (roi >= 250).mean() > PUTIH_MAKS:
        return "Foto terlalu terang"

    if cv2.Laplacian(pertegas_kontras(roi), cv2.CV_64F).var() < TAJAM_MIN:
        return "Foto kurang jelas, tahan tangan lebih diam"

    return None
    # None                                   ROI layak dipakai
    # "Foto terlalu gelap, tambah cahaya"     ROI ditolak beserta alasannya
