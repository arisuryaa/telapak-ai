"""API Flask Telapak AI. Jalankan: python app.py, dokumentasi di /api/docs."""

import math
import os
import sys

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from sqlalchemy.orm import Session

import db
import model
from matching import hitung_jarak
from pipeline import baca_foto, proses_foto
from steps import susun_langkah

JUMLAH_SAMPEL = 8  # foto per tangan saat mendaftar
BATAS_MIN = 0.05
BATAS_MAKS = 1.0
DATABASE_BAWAAN = "mysql+pymysql://root:@localhost:3306/telapak_ai"
FOLDER_BACKEND = os.path.dirname(os.path.abspath(__file__))

# Swagger UI (dari CDN) yang membaca openapi.yaml
HALAMAN_DOCS = """<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <title>Telapak AI API</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui.css">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui-bundle.js"></script>
  <script>SwaggerUIBundle({ url: "/api/openapi.yaml", dom_id: "#swagger-ui" });</script>
</body>
</html>"""


# Membuat balasan error JSON {"pesan": ...} dengan kode status tertentu.
def galat(pesan, status=400, **tambahan):
    """Balasan error {"pesan": ...}."""
    return jsonify({"pesan": pesan, **tambahan}), status
    # ({"pesan": "Foto tidak valid"}, 400)   dikirim ke klien sebagai JSON berkode 400


# Membaca batas jarak dari request dan menjaganya di antara 0,05 dan 1,0.
def baca_batas(nilai, bawaan):
    """Batas dari request, dijaga di antara BATAS_MIN dan BATAS_MAKS."""
    try:
        batas = float(nilai)
    except (TypeError, ValueError):
        return bawaan

    return min(BATAS_MAKS, max(BATAS_MIN, batas))
    # "0.3" -> 0.3     "abc" -> nilai bawaan     5 -> 1.0 (dibatasi di antara 0,05 dan 1,0)


# Mengecek bahwa embedding dari klien berisi persis 8 daftar angka yang sama panjang.
def embedding_valid(embedding):
    """True kalau berisi JUMLAH_SAMPEL daftar angka yang sama panjang."""
    if not isinstance(embedding, list) or len(embedding) != JUMLAH_SAMPEL:
        return False

    for sampel in embedding:
        if not isinstance(sampel, list) or len(sampel) == 0 or len(sampel) != len(embedding[0]):
            return False

        for angka in sampel:
            if isinstance(angka, bool) or not isinstance(angka, (int, float)):
                return False

            if not math.isfinite(angka):
                return False

    return True
    # True   kalau persis 8 daftar angka sama panjang
    # False  kalau jumlahnya salah, panjangnya beda, atau ada isi yang bukan angka


# Menentukan model yang dipakai request; kosong = model pertama yang tersedia.
def pilih_model(body):
    """Kembalikan (nama_model, pesan_galat). Kosong = model pertama yang tersedia."""
    tersedia = model.model_tersedia()
    nama = body.get("model") or (tersedia[0] if tersedia else None)

    if nama is not None and nama not in tersedia:
        return None, f"Model tidak dikenal: {nama}"

    return nama, None
    # {}                     ->  ("gabungan", None)
    # {"model": "resnet50"} ->  ("resnet50", None)
    # {"model": "xyz"}      ->  (None, "Model tidak dikenal: xyz")


# Membuat aplikasi Flask: sambung ke database dan daftarkan semua rute /api/...
def create_app(database_url=None):
    load_dotenv(os.path.join(FOLDER_BACKEND, ".env"))
    database_url = database_url or os.environ.get("DATABASE_URL", DATABASE_BAWAAN)

    app = Flask(__name__)
    engine = db.buat_engine(database_url)

    # Halaman dokumentasi API (Swagger UI) di /api/docs.
    @app.get("/api/docs")
    def docs():
        return HALAMAN_DOCS
        # halaman HTML Swagger UI (butuh internet untuk memuat tampilannya)

    # Mengirim berkas openapi.yaml yang dibaca Swagger UI.
    @app.get("/api/openapi.yaml")
    def openapi():
        return send_from_directory(FOLDER_BACKEND, "openapi.yaml", mimetype="text/yaml")
        # isi berkas backend/openapi.yaml

    # Memberi frontend daftar model yang tersedia, batas bawaan, dan jumlah sampel.
    @app.get("/api/pengaturan")
    def pengaturan():
        tersedia = model.model_tersedia()

        return jsonify(
            {
                "model_tersedia": tersedia,
                "model_siap": len(tersedia) > 0,
                "jumlah_sampel": JUMLAH_SAMPEL,
                "batas_bawaan": {nama: model.BATAS_BAWAAN[nama] for nama in tersedia},
                "batas_min": BATAS_MIN,
                "batas_maks": BATAS_MAKS,
            }
        )
        # {"model_tersedia": ["gabungan", "resnet50", "vgg16"], "model_siap": true, "jumlah_sampel": 8,
        #  "batas_bawaan": {"gabungan": 0.42, "resnet50": 0.44, "vgg16": 0.32},
        #  "batas_min": 0.05, "batas_maks": 1.0}

    # Mengenali pemilik telapak dari satu foto: ROI, embedding, jarak ke tangan terdaftar,
    # lalu keputusan dikenali atau tidak.
    @app.post("/api/scan")
    def scan():
        body = request.get_json(silent=True) or {}

        foto = baca_foto(body.get("foto"))
        if foto is None:
            return galat("Foto tidak valid")

        nama_model, pesan_galat = pilih_model(body)
        if pesan_galat:
            return galat(pesan_galat)

        batas = baca_batas(body.get("batas"), model.BATAS_BAWAAN.get(nama_model, 0.45))

        hasil = proses_foto(foto, nama_model)
        if hasil["gagal"]:
            return jsonify(
                {
                    "status": "gagal",
                    "pesan": hasil["gagal"],
                    "model": nama_model,
                    "terdekat": None,
                    "batas": batas,
                    "jarak": [],
                    "langkah": susun_langkah(hasil),
                }
            )

        with Session(engine) as s:
            semua = db.semua_tangan(s, nama_model)

        # Kanan hanya dibandingkan dengan kanan, kiri dengan kiri
        terdaftar = [t for t in semua if t["sisi"] == hasil["sisi"]]
        jarak = hitung_jarak(hasil["embedding"], terdaftar)
        terdekat = jarak[0] if jarak else None

        if terdekat is None:
            status = "tidak_dikenal"
            pesan = f"Belum ada tangan {hasil['sisi']} yang terdaftar dengan model ini"
        elif terdekat["jarak"] < batas:
            status, pesan = "dikenali", f"Dikenali sebagai {terdekat['nama']}"
        else:
            status, pesan = "tidak_dikenal", "Tidak dikenal"

        return jsonify(
            {
                "status": status,
                "pesan": pesan,
                "model": nama_model,
                "terdekat": terdekat,
                "batas": batas,
                "jarak": jarak,
                "langkah": susun_langkah(hasil, jarak, batas),
            }
        )
        # {"status": "dikenali", "pesan": "Dikenali sebagai Ani", "model": "resnet50",
        #  "terdekat": {"nama": "Ani", "sisi": "kanan", "jarak": 0.115, ...}, "batas": 0.45,
        #  "jarak": [jarak ke tiap tangan terdaftar], "langkah": [6 kartu langkah]}
        # status lain: "tidak_dikenal" (jarak terkecil >= batas, atau belum ada data) dan
        #              "gagal" (foto ditolak, alasannya ada di "pesan")

    # Memproses satu foto sampel saat mendaftar dan mengembalikan embedding-nya (belum disimpan).
    @app.post("/api/sampel")
    def sampel():
        body = request.get_json(silent=True) or {}

        foto = baca_foto(body.get("foto"))
        if foto is None:
            return galat("Foto tidak valid")

        nama_model, pesan_galat = pilih_model(body)
        if pesan_galat:
            return galat(pesan_galat)

        hasil = proses_foto(foto, nama_model)
        if hasil["gagal"]:
            return jsonify(
                {"valid": False, "pesan": hasil["gagal"], "sisi": hasil["sisi"], "embedding": None}
            )

        return jsonify(
            {
                "valid": True,
                "pesan": "Sampel diterima",
                "sisi": hasil["sisi"],
                "embedding": hasil["embedding"],
            }
        )
        # diterima: {"valid": true, "pesan": "Sampel diterima", "sisi": "kiri", "embedding": [2048 angka]}
        # ditolak:  {"valid": false, "pesan": "Buka semua jari", "sisi": "kiri", "embedding": null}

    # Menyimpan 8 embedding satu tangan ke database (orang baru atau orang yang sudah ada).
    @app.post("/api/orang")
    def simpan_orang():
        body = request.get_json(silent=True) or {}

        if body.get("persetujuan") is not True:
            return galat("Pendaftaran butuh persetujuan")

        nama_model, pesan_galat = pilih_model(body)
        if pesan_galat:
            return galat(pesan_galat)

        if nama_model is None:
            return galat("Model belum ada")

        sisi = body.get("sisi")
        if sisi not in db.SISI:
            return galat("Sisi tangan harus kiri atau kanan")

        if not embedding_valid(body.get("embedding")):
            return galat(f"Data sampel tidak lengkap, butuh {JUMLAH_SAMPEL} embedding")

        # Tanpa orang_id = orang baru, jadi datanya harus lengkap
        orang_id = body.get("orang_id")
        if orang_id is None:
            nama = str(body.get("nama", "")).strip()
            umur = body.get("umur")

            if not nama or len(nama) > 100:
                return galat("Nama wajib diisi (maks. 100 karakter)")

            if isinstance(umur, bool) or not isinstance(umur, int) or not 1 <= umur <= 120:
                return galat("Umur harus angka 1–120")

            if body.get("status") not in db.STATUS:
                return galat("Status tidak dikenal")

        with Session(engine) as s:
            if orang_id is None:
                orang_id = db.tambah_orang(s, nama, umur, body["status"]).id
            elif s.get(db.Orang, orang_id) is None:
                return galat("Orang tidak ditemukan", 404)

            sudah_ada = db.cari_tangan(s, orang_id, sisi, nama_model) is not None
            if sudah_ada and body.get("ganti") is not True:
                return galat(
                    f"Tangan {sisi} sudah terdaftar dengan model {nama_model}. Ganti data lama?",
                    409,
                    perlu_konfirmasi=True,
                )

            db.simpan_tangan(s, orang_id, sisi, body["embedding"], nama_model)
            s.commit()

            return jsonify({"orang": db.ambil_orang(s, orang_id)}), 201
            # 201: {"orang": {"id": 1, "nama": "Ani", "umur": 21, "status": "mahasiswa",
            #                 "tangan": [{"sisi": "kanan", "model": "resnet50"}], "dibuat_pada": "..."}}
            # 409: {"pesan": "Tangan kanan sudah terdaftar dengan model resnet50. Ganti data lama?",
            #       "perlu_konfirmasi": true}

    # Daftar semua orang terdaftar.
    @app.get("/api/orang")
    def daftar():
        with Session(engine) as s:
            return jsonify(db.daftar_orang(s))
            # [{"id": 1, "nama": "Ani", ...}, ...]   atau [] kalau belum ada yang terdaftar

    # Data satu orang berdasarkan id.
    @app.get("/api/orang/<int:orang_id>")
    def detail(orang_id):
        with Session(engine) as s:
            orang = db.ambil_orang(s, orang_id)

        if orang is None:
            return galat("Orang tidak ditemukan", 404)

        return jsonify(orang)
        # {"id": 1, "nama": "Ani", ...}
        # 404: {"pesan": "Orang tidak ditemukan"}   kalau id tidak ada

    # Menghapus satu orang (tangannya ikut terhapus).
    @app.delete("/api/orang/<int:orang_id>")
    def hapus(orang_id):
        with Session(engine) as s:
            ada = db.hapus_orang(s, orang_id)
            s.commit()

        if not ada:
            return galat("Orang tidak ditemukan", 404)

        return "", 204
        # 204 tanpa isi kalau berhasil;  404 {"pesan": "Orang tidak ditemukan"} kalau id tidak ada

    # Menghapus semua orang terdaftar.
    @app.delete("/api/orang")
    def hapus_semua():
        with Session(engine) as s:
            jumlah = db.hapus_semua(s)
            s.commit()

        return jsonify({"dihapus": jumlah})
        # {"dihapus": 2}

    return app
    # aplikasi Flask dengan semua rute /api/...;  create_app("sqlite://") = database sementara untuk tes


if __name__ == "__main__":
    try:
        app = create_app()
    except db.DatabaseTidakTersedia as e:
        print(e)
        sys.exit(1)

    print("Memuat model:", ", ".join(model.model_tersedia()) or "belum ada")
    model.muat_semua()
    app.run(port=5000)
