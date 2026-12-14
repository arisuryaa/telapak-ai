"""Tabel MySQL (orang, tangan) dan fungsi baca/tulis. Foto tidak disimpan, hanya embedding."""

from datetime import datetime

from sqlalchemy import JSON, DateTime, Enum, ForeignKey, String, create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

STATUS = ("mahasiswa", "dosen", "staf", "tamu")
SISI = ("kiri", "kanan")


class DatabaseTidakTersedia(Exception):
    """MySQL tidak bisa dihubungi."""


class Base(DeclarativeBase):
    pass


class Orang(Base):
    __tablename__ = "orang"

    id: Mapped[int] = mapped_column(primary_key=True)
    nama: Mapped[str] = mapped_column(String(100))
    umur: Mapped[int]
    status: Mapped[str] = mapped_column(Enum(*STATUS, name="status"))
    dibuat_pada: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    tangan: Mapped[list["Tangan"]] = relationship(
        back_populates="orang", cascade="all, delete-orphan"
    )


class Tangan(Base):
    __tablename__ = "tangan"

    id: Mapped[int] = mapped_column(primary_key=True)
    orang_id: Mapped[int] = mapped_column(ForeignKey("orang.id", ondelete="CASCADE"))
    sisi: Mapped[str] = mapped_column(Enum(*SISI, name="sisi"))
    # Embedding dari model berbeda tidak bisa dibandingkan, jadi modelnya dicatat
    model: Mapped[str] = mapped_column(String(50))
    # Satu embedding per foto sampel: [[0.1, -0.2, ...], ...]
    embedding: Mapped[list] = mapped_column(JSON)
    dibuat_pada: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    orang: Mapped[Orang] = relationship(back_populates="tangan")


# Menyambung ke database; database dan tabel dibuat otomatis kalau belum ada.
def buat_engine(url):
    """Hubungkan ke database; database dan tabel dibuat kalau belum ada."""
    u = make_url(url)

    try:
        if u.get_backend_name() == "mysql":
            tanpa_nama_db = u._replace(database=None)
            with create_engine(tanpa_nama_db).connect() as conn:
                conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{u.database}`"))

        engine = create_engine(url, pool_pre_ping=True)
        Base.metadata.create_all(engine)
    except OperationalError as e:
        raise DatabaseTidakTersedia(
            f"MySQL tidak bisa dihubungi di {u.host}:{u.port or 3306}. "
            "Nyalakan MySQL di Laragon lalu jalankan ulang."
        ) from e

    return engine
    # engine yang siap dipakai Session
    # kalau MySQL mati: DatabaseTidakTersedia("MySQL tidak bisa dihubungi di localhost:3306. ...")


# Menambah satu orang baru.
def tambah_orang(s, nama, umur, status):
    orang = Orang(nama=nama, umur=umur, status=status)
    s.add(orang)
    s.flush()  # supaya orang.id langsung terisi

    return orang
    # objek Orang dengan id sudah terisi, mis. Orang(id=1, nama="Ani", umur=21, status="mahasiswa")


# Mencari satu tangan (orang, sisi, model) di database.
def cari_tangan(s, orang_id, sisi, model):
    return s.scalar(
        select(Tangan).where(
            Tangan.orang_id == orang_id, Tangan.sisi == sisi, Tangan.model == model
        )
    )
    # objek Tangan kalau sudah terdaftar;  None kalau belum


# Menyimpan 8 embedding satu tangan; kalau sudah ada, embedding lamanya diganti.
def simpan_tangan(s, orang_id, sisi, embedding, model):
    """Simpan embedding satu tangan; kalau sudah ada, diganti."""
    tangan = cari_tangan(s, orang_id, sisi, model)

    if tangan is None:
        tangan = Tangan(orang_id=orang_id, sisi=sisi, model=model)
        s.add(tangan)

    tangan.embedding = embedding
    # tidak mengembalikan apa-apa; baru permanen setelah s.commit()


# Mengambil semua tangan terdaftar untuk satu model (dipakai saat scan).
def semua_tangan(s, model):
    """Semua tangan terdaftar untuk satu model."""
    baris = s.scalars(select(Tangan).where(Tangan.model == model))

    return [
        {
            "tangan_id": t.id,
            "orang_id": t.orang.id,
            "nama": t.orang.nama,
            "sisi": t.sisi,
            "embedding": t.embedding,
        }
        for t in baris
    ]
    # [{"tangan_id": 1, "orang_id": 1, "nama": "Ani", "sisi": "kanan",
    #   "embedding": [[...], [...], ... 8 daftar angka]}, ...]


# Mengubah satu objek Orang menjadi dict yang siap dikirim sebagai JSON.
def orang_ke_dict(orang):
    return {
        "id": orang.id,
        "nama": orang.nama,
        "umur": orang.umur,
        "status": orang.status,
        "tangan": [{"sisi": t.sisi, "model": t.model} for t in orang.tangan],
        "dibuat_pada": orang.dibuat_pada.isoformat(),
    }
    # {"id": 1, "nama": "Ani", "umur": 21, "status": "mahasiswa",
    #  "tangan": [{"sisi": "kanan", "model": "resnet50"}], "dibuat_pada": "2026-12-14T16:18:48"}


# Mengambil semua orang terdaftar, urut nama.
def daftar_orang(s):
    return [orang_ke_dict(o) for o in s.scalars(select(Orang).order_by(Orang.nama))]
    # [{"id": 1, "nama": "Ani", ...}, {"id": 2, "nama": "Budi", ...}]   atau [] kalau belum ada


# Mengambil satu orang berdasarkan id.
def ambil_orang(s, orang_id):
    orang = s.get(Orang, orang_id)

    return None if orang is None else orang_ke_dict(orang)
    # dict satu orang (seperti orang_ke_dict)  atau  None kalau id tidak ada


# Menghapus satu orang beserta tangannya.
def hapus_orang(s, orang_id):
    """False kalau orangnya tidak ada."""
    orang = s.get(Orang, orang_id)

    if orang is None:
        return False

    s.delete(orang)

    return True
    # True (orang dan tangannya dihapus)  atau  False (id tidak ada)


# Menghapus semua orang beserta tangannya.
def hapus_semua(s):
    """Kembalikan jumlah orang yang dihapus."""
    semua = s.scalars(select(Orang)).all()

    for orang in semua:
        s.delete(orang)

    return len(semua)
    # jumlah orang yang dihapus, mis. 2   (0 kalau sudah kosong)
