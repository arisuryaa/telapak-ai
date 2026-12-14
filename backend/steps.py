"""Menyusun kartu langkah untuk halaman Hasil."""

import base64

import cv2
from mediapipe.python.solutions import hands as mp_hands  # impor langsung agar Pylance tidak error

# Warna BGR
HIJAU = (0, 200, 0)
MERAH = (0, 0, 255)
KUNING = (0, 190, 255)


# Mengubah gambar menjadi teks data URL supaya bisa langsung ditampilkan browser di <img src>.
def ke_data_url(gambar, format=".jpg"):
    """Gambar -> data URL supaya bisa langsung tampil di browser."""
    ok, isi = cv2.imencode(format, gambar)
    if not ok:
        raise ValueError("gambar tidak bisa diubah")

    jenis = "image/jpeg" if format == ".jpg" else "image/png"

    return f"data:{jenis};base64," + base64.b64encode(isi.tobytes()).decode("ascii")
    # "data:image/jpeg;base64,/9j/4AAQSkZJRgABA..."   (teks panjang, ±150.000 karakter untuk satu foto)


# Menggambar kerangka tangan (garis hijau) dan 21 titik (merah) di atas foto.
def gambar_titik_tangan(foto, titik):
    """Kerangka tangan dan 21 titiknya."""
    tinggi, lebar = foto.shape[:2]
    hasil = foto.copy()
    piksel = [(int(p.x * lebar), int(p.y * tinggi)) for p in titik]

    for a, b in mp_hands.HAND_CONNECTIONS:
        cv2.line(hasil, piksel[a], piksel[b], HIJAU, 2)

    for p in piksel:
        cv2.circle(hasil, p, 4, MERAH, -1)

    return hasil
    # foto yang sama ukurannya, (1200, 1600, 3), dengan kerangka tangan tergambar


# Menggambar kotak ROI (hijau) dan garis pangkal jari (kuning) pada foto yang sudah diluruskan.
def gambar_kotak_roi(roi):
    """Kotak ROI (hijau) dan garis pangkal jari (kuning) di foto yang diluruskan."""
    hasil = roi["foto_lurus"].copy()
    x1, y1, x2, y2 = roi["kotak"]

    cv2.rectangle(hasil, (x1, y1), (x2, y2), HIJAU, 3)
    cv2.line(hasil, roi["garis"][0], roi["garis"][1], KUNING, 3)

    return hasil
    # foto yang sudah diluruskan, (1200, 1600, 3), dengan kotak ROI dan garis pangkal jari


# Menyusun kartu langkah pemrosesan (judul, penjelasan, gambar, angka) untuk halaman Hasil.
def susun_langkah(hasil, jarak=None, batas=None):
    """Langkah hanya muncul kalau datanya ada, jadi foto yang ditolak tampil sebagian."""
    foto = hasil["foto"]
    langkah = [
        {
            "judul": "Foto dari kamera",
            "penjelasan": "Satu foto diambil dari webcam ketika tangan sudah memenuhi syarat.",
            "gambar": [{"label": "Foto asli", "src": ke_data_url(foto)}],
            "angka": {"resolusi": f"{foto.shape[1]}×{foto.shape[0]}"},
        }
    ]

    if hasil["titik"] is not None:
        langkah.append(
            {
                "judul": "Deteksi tangan",
                "penjelasan": "MediaPipe menemukan 21 titik pada tangan. Garis hijau adalah kerangka tangan.",
                "gambar": [
                    {
                        "label": "21 titik",
                        "src": ke_data_url(gambar_titik_tangan(foto, hasil["titik"])),
                    }
                ],
                "angka": {"jumlah titik": 21, "sisi": hasil["sisi"]},
            }
        )

    roi = hasil["roi"]
    if roi is not None:
        langkah.append(
            {
                "judul": "Telapak diluruskan",
                "penjelasan": (
                    "Foto diputar sampai garis pangkal jari (kuning) mendatar, "
                    "lalu kotak telapak (hijau) dipotong."
                ),
                "gambar": [{"label": "Foto diluruskan", "src": ke_data_url(gambar_kotak_roi(roi))}],
                "angka": {"sudut putar": f"{roi['sudut']:.1f}°"},
            }
        )

        langkah.append(
            {
                "judul": "ROI abu-abu",
                "penjelasan": "Kotak telapak diubah menjadi abu-abu lalu diperkecil ke 128×128.",
                "gambar": [
                    {"label": "Potongan berwarna", "src": ke_data_url(roi["potongan"], ".png")},
                    {"label": "Abu-abu 128×128", "src": ke_data_url(roi["roi"], ".png")},
                ],
                "angka": {"ukuran ROI": "128×128"},
            }
        )

    if hasil["embedding"] is not None:
        penjelasan = (
            "Model mengubah ROI abu-abu menjadi daftar angka (embedding) yang "
            "menggambarkan ciri telapak."
        )

        if hasil["model"] == "gabungan":
            penjelasan = (
                "ResNet50 dan VGG16 memproses ROI yang sama. Kedua embedding (2048 + 4096 angka) "
                "disambung dengan bobot sama, sehingga jarak gabungan = rata-rata jarak kedua model."
            )

        langkah.append(
            {
                "judul": "Model: embedding",
                "penjelasan": penjelasan,
                "gambar": [],
                "angka": {
                    "model": hasil["model"],
                    "jumlah angka": len(hasil["embedding"]),
                    "waktu model": f"{hasil['waktu_model_ms']} ms",
                },
            }
        )

    if jarak is not None:
        langkah.append(
            {
                "judul": "Pencocokan",
                "penjelasan": (
                    "Embedding scan dibandingkan dengan setiap tangan terdaftar memakai jarak kosinus "
                    "(0 = sama persis). Jarak terkecil di bawah batas berarti dikenali."
                ),
                "gambar": [],
                "angka": {"batas": batas},
                "jarak": jarak,
            }
        )

    for nomor, l in enumerate(langkah, start=1):
        l["no"] = nomor

    return langkah
    # [{"no": 1, "judul": "Foto dari kamera", "penjelasan": "...", "gambar": [...], "angka": {...}},
    #  {"no": 2, "judul": "Deteksi tangan", ...}, {"no": 3, "judul": "Telapak diluruskan", ...},
    #  {"no": 4, "judul": "ROI abu-abu", ...}, {"no": 5, "judul": "Model: embedding", ...}]
    # langkah "Pencocokan" ditambahkan kalau ada jarak (6 kartu); foto yang ditolak awal hanya
    # punya sebagian kartu
