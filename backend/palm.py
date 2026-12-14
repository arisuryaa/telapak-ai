"""Deteksi tangan dan potong ROI telapak."""

from typing import Any

import cv2
from mediapipe.python.solutions import hands as mp_hands
import numpy as np

UKURAN_ROI = 128  # piksel
LEBAR_TELAPAK_MIN = 40  # piksel; lebih kecil = tangan terlalu jauh
BAGIAN_LUAR_MAKS = 0.01  # maks. 1% isi ROI boleh berasal dari luar foto

_hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.6)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


# Menjalankan MediaPipe pada foto untuk menemukan 21 titik tangan dan label tangan kiri/kanan.
def deteksi_tangan(foto):
    """Kembalikan (21 titik tangan, "Left"/"Right"), atau None kalau tidak ada tangan."""
    hasil: Any = _hands.process(cv2.cvtColor(foto, cv2.COLOR_BGR2RGB))  # atribut MediaPipe dinamis
    if not hasil.multi_hand_landmarks:
        return None

    titik = hasil.multi_hand_landmarks[0].landmark
    label = hasil.multi_handedness[0].classification[0].label

    return titik, label
    # (21 titik, "Right")   titik[8].x = 0.597 dan titik[8].y = 0.795 (pecahan 0-1)
    #                       "Right" dari MediaPipe berarti tangan KIRI (lihat sisi_dari_label)
    # None                  kalau tidak ada tangan di foto


# Mengubah koordinat satu titik MediaPipe (pecahan 0-1) menjadi piksel pada foto.
def ke_piksel(titik, nomor, lebar, tinggi):
    """Titik MediaPipe (0..1) -> [x, y] piksel."""
    return np.array([titik[nomor].x * lebar, titik[nomor].y * tinggi])
    # titik 8 dengan x = 0,5 dan y = 0,25 pada foto 1600 x 1200  ->  array([800., 300.])


# Memutar foto agar garis pangkal jari mendatar, memotong kotak telapak, lalu mengubahnya
# menjadi ROI abu-abu 128x128.
def potong_roi(foto, titik):
    """Potong ROI telapak 128x128 abu-abu.

    Kembalikan dict (roi, potongan, foto_lurus, kotak, garis, sudut), atau None kalau tangan
    terlalu kecil atau kotaknya keluar dari foto.
    """
    tinggi, lebar = foto.shape[:2]
    p5 = ke_piksel(titik, 5, lebar, tinggi)  # pangkal telunjuk
    p17 = ke_piksel(titik, 17, lebar, tinggi)  # pangkal kelingking
    p0 = ke_piksel(titik, 0, lebar, tinggi)  # pergelangan

    lebar_telapak = float(np.linalg.norm(p17 - p5))
    if lebar_telapak < LEBAR_TELAPAK_MIN:
        return None

    # 1. Putar foto supaya garis p5-p17 mendatar
    sudut = float(np.degrees(np.arctan2(p17[1] - p5[1], p17[0] - p5[0])))
    pusat = (p5 + p17) / 2
    putar = cv2.getRotationMatrix2D((float(pusat[0]), float(pusat[1])), sudut, 1.0)
    foto_lurus = cv2.warpAffine(foto, putar, (lebar, tinggi))

    # Pergelangan di bawah garis (1) atau di atas (-1, tangan terbalik)?
    p0_lurus = putar @ np.array([p0[0], p0[1], 1.0])
    arah = 1 if p0_lurus[1] > pusat[1] else -1

    # 2. Kotak selebar telapak, dari 0,15 sampai 1,15 lebar telapak di bawah garis
    s = lebar_telapak
    y_a = pusat[1] + arah * 0.15 * s
    y_b = pusat[1] + arah * 1.15 * s
    x1, x2 = int(pusat[0] - s / 2), int(pusat[0] + s / 2)
    y1, y2 = int(min(y_a, y_b)), int(max(y_a, y_b))

    if x1 < 0 or y1 < 0 or x2 > lebar or y2 > tinggi:
        return None

    # Setelah diputar, sudut foto bisa kosong (hitam). Tolak kalau ROI kena bagian itu.
    putih = np.full((tinggi, lebar), 255, np.uint8)
    di_dalam_foto = cv2.warpAffine(putih, putar, (lebar, tinggi))[y1:y2, x1:x2]

    if (di_dalam_foto < 128).mean() > BAGIAN_LUAR_MAKS:
        return None

    # 3. Potong, jari selalu di atas, ubah ke abu-abu
    potongan = foto_lurus[y1:y2, x1:x2]
    if arah == -1:
        potongan = cv2.rotate(potongan, cv2.ROTATE_180)

    abu = cv2.cvtColor(potongan, cv2.COLOR_BGR2GRAY)
    garis = [putar @ np.array([p[0], p[1], 1.0]) for p in (p5, p17)]

    return {
        "roi": cv2.resize(abu, (UKURAN_ROI, UKURAN_ROI)),
        "potongan": potongan.copy(),
        "foto_lurus": foto_lurus,
        "kotak": (x1, y1, x2, y2),
        "garis": [(int(x), int(y)) for x, y in garis],
        "sudut": sudut,
    }
    # {"roi": array 128x128 abu-abu, "potongan": potongan berwarna, "foto_lurus": foto yang diputar,
    #  "kotak": (577, 487, 948, 858), "garis": [(577, 431), (948, 431)], "sudut": -169.0}
    # None  kalau tangan terlalu kecil atau kotak ROI keluar dari foto


# Menaikkan kontras lokal ROI dengan CLAHE (hanya dipakai untuk mengecek ketajaman).
def pertegas_kontras(roi):
    """CLAHE: ratakan kontras per kotak kecil (dipakai cek ketajaman ROI)."""
    return _CLAHE.apply(roi)
    # array 128x128 (uint8) dengan kontras lokal yang lebih tegas
