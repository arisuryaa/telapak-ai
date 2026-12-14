"""Proses satu foto: deteksi tangan, cek aturan, potong ROI, buat embedding."""

import base64
import time

import cv2
import numpy as np

import model
import palm
from validation import cek_kualitas_roi, jari_terbuka, menghadap_kamera, sisi_dari_label


# Mengubah teks base64 dari browser menjadi foto (array angka).
def baca_foto(data_url):
    """Data URL base64 dari browser -> gambar BGR. None kalau rusak."""
    try:
        data = base64.b64decode(data_url.split(",", 1)[-1], validate=True)
    except (ValueError, TypeError, AttributeError):
        return None

    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    # array foto berbentuk (1200, 1600, 3), urutan warna BGR
    # None  kalau teksnya bukan gambar base64 yang valid


# Memproses satu foto lewat semua gerbang (tangan, jari, telapak, ROI, kualitas), lalu membuat embedding.
def proses_foto(foto, nama_model):
    """Berhenti di cek pertama yang gagal; alasannya ada di hasil["gagal"]."""
    hasil = {
        "foto": foto,
        "titik": None,
        "sisi": None,
        "roi": None,
        "model": nama_model,
        "embedding": None,
        "waktu_model_ms": None,
        "gagal": None,
    }
    tinggi, lebar = foto.shape[:2]

    # 1. Cari tangan
    deteksi = palm.deteksi_tangan(foto)
    if deteksi is None:
        hasil["gagal"] = "Tangan tidak terdeteksi"
        return hasil

    titik, label = deteksi
    hasil["titik"] = titik
    hasil["sisi"] = sisi_dari_label(label)

    # 2. Cek posisi tangan
    if not jari_terbuka(titik, lebar, tinggi):
        hasil["gagal"] = "Buka semua jari"
        return hasil

    if not menghadap_kamera(titik, hasil["sisi"], lebar, tinggi):
        hasil["gagal"] = "Tunjukkan telapak tangan, bukan punggung tangan"
        return hasil

    # 3. Potong ROI dan cek kualitasnya
    roi = palm.potong_roi(foto, titik)
    if roi is None:
        hasil["gagal"] = "Tangan terlalu dekat/jauh atau keluar dari bingkai"
        return hasil

    hasil["roi"] = roi

    alasan = cek_kualitas_roi(roi["roi"])
    if alasan:
        hasil["gagal"] = alasan
        return hasil

    # 4. ROI -> embedding
    if nama_model is None:
        hasil["gagal"] = "Model belum ada. Jalankan training dulu: training/latih.py"
        return hasil

    mulai = time.perf_counter()
    hasil["embedding"] = [float(x) for x in model.buat_embedding(roi["roi"], nama_model)]
    hasil["waktu_model_ms"] = round(1000 * (time.perf_counter() - mulai), 1)

    return hasil
    # berhasil: {"foto": ..., "titik": 21 titik, "sisi": "kiri", "roi": {...}, "model": "resnet50",
    #           "embedding": [2048 angka], "waktu_model_ms": 12.7, "gagal": None}
    # gagal:    "gagal" berisi alasan ("Tangan tidak terdeteksi", "Buka semua jari", ...);
    #           bagian yang belum sempat dikerjakan tetap None
