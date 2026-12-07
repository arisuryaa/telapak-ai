"""Deteksi tangan, potong ROI telapak, dan ambil garis telapak (Otsu)."""

import cv2
import mediapipe as mp
import numpy as np

UKURAN_ROI = 128  # piksel
LEBAR_TELAPAK_MIN = 40  # piksel; lebih kecil = tangan terlalu jauh
BAGIAN_LUAR_MAKS = 0.01  # maks. 1% isi ROI boleh berasal dari luar foto
LUAS_GARIS_MIN = 40  # piksel; bintik lebih kecil dianggap noise

_hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=1, min_detection_confidence=0.6
)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
_KUAS_BLACKHAT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def deteksi_tangan(foto):
    """Kembalikan (21 titik tangan, "Left"/"Right"), atau None kalau tidak ada tangan."""
    hasil = _hands.process(cv2.cvtColor(foto, cv2.COLOR_BGR2RGB))
    if not hasil.multi_hand_landmarks:
        return None

    titik = hasil.multi_hand_landmarks[0].landmark
    label = hasil.multi_handedness[0].classification[0].label

    return titik, label


def ke_piksel(titik, nomor, lebar, tinggi):
    """Titik MediaPipe (0..1) -> [x, y] piksel."""
    return np.array([titik[nomor].x * lebar, titik[nomor].y * tinggi])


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


def pertegas_kontras(roi):
    """CLAHE: ratakan kontras per kotak kecil supaya garis lebih jelas."""
    return _CLAHE.apply(roi)


def garis_telapak(roi):
    """Garis telapak hitam di latar putih.

    Otsu langsung pada ROI hanya memisahkan terang dan bayangan, jadi garisnya ditonjolkan dulu.
    """
    # 1. Pertegas kontras dan haluskan noise
    halus = cv2.GaussianBlur(pertegas_kontras(roi), (3, 3), 0)

    # 2. Black-hat: ambil bagian gelap yang tipis (garis), buang bayangan yang lebar
    blackhat = cv2.morphologyEx(halus, cv2.MORPH_BLACKHAT, _KUAS_BLACKHAT)

    # 3. Otsu memilih batas otomatis: garis vs kulit
    _, biner = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Buang bintik kecil; garis telapak panjang
    jumlah, label, info, _ = cv2.connectedComponentsWithStats(biner, connectivity=8)
    garis = np.zeros_like(biner)

    for i in range(1, jumlah):  # 0 = latar
        if info[i, cv2.CC_STAT_AREA] >= LUAS_GARIS_MIN:
            garis[label == i] = 255

    return 255 - garis
