"""Bandingkan ResNet50, VGG16, dan Gabungan: isi tiap layer, parameter, waktu, dan akurasi.

Yang dicetak ke terminal:
  1. Tabel layer tiap model untuk satu citra 128x128x3 (bentuk output dan jumlah parameter).
  2. Tabel perbandingan ketiga model (parameter, ukuran, waktu latih, waktu proses, akurasi).
  3. Analisis singkat dari angka-angka itu.

Angka akurasi dan waktu latih dibaca dari folder hasil/ (hasil latih.py dan uji_pencocokan.py),
jadi model tidak perlu dilatih ulang. Waktu proses per foto diukur langsung saat skrip ini jalan.

Jalankan dari folder proyek:
  .venv\\Scripts\\python training\\bandingkan_model.py
  .venv\\Scripts\\python training\\bandingkan_model.py --ringkas      (layer berparameter dan pooling)
  .venv\\Scripts\\python training\\bandingkan_model.py --tanpa-layer  (hanya tabel perbandingan)
"""

import argparse  # baca pilihan dari terminal
import csv  # baca riwayat epoch
import json  # baca hasil training dan pencocokan
import sys  # atur penulisan ke terminal
import time  # ukur waktu proses
from pathlib import Path  # kelola alamat folder

import torch  # PyTorch
from torch import nn  # lapisan jaringan
from torchvision import models  # ResNet50 dan VGG16 (strukturnya saja, tanpa bobot)

FOLDER_PROYEK = Path(__file__).resolve().parent.parent
FOLDER_HASIL = FOLDER_PROYEK / "hasil"

UKURAN_CITRA = (1, 3, 128, 128)  # satu citra: 3 saluran, tinggi 128, lebar 128 (128x128x3)
NAMA_MODEL = ["resnet50", "vgg16"]
JUDUL = {"resnet50": "ResNet50", "vgg16": "VGG16", "gabungan": "Gabungan"}
PERANGKAT = "cuda" if torch.cuda.is_available() else "cpu"

# Layer ini tidak punya parameter, tetapi tetap tampil di tabel lengkap. Mode --ringkas
# hanya menampilkan layer di bawah ini.
LAYER_RINGKAS = (nn.Conv2d, nn.Linear, nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)


# Mengubah angka menjadi teks berformat Indonesia: titik untuk ribuan, koma untuk desimal.
def angka(nilai, desimal=0):
    """12345.6 -> "12.345,6" (desimal=1)."""
    teks = f"{nilai:,.{desimal}f}"

    return teks.replace(",", "_").replace(".", ",").replace("_", ".")
    # angka(23942420)   -> "23.942.420"
    # angka(0.0437 * 100, 1) -> "4,4"


# Mengubah lama waktu dalam detik menjadi "7,5 menit" atau "25,4 menit".
def teks_menit(detik):
    """449.3 -> "7,5 menit (449 detik)"."""
    return f"{angka(detik / 60, 1)} menit ({angka(detik)} detik)"


# Membuat ResNet50/VGG16 kosong (tanpa bobot) dengan lapisan terakhir seperti saat training.
def buat_struktur(nama, jumlah_class, tanpa_penebak=False):
    """Bentuk model sama dengan training/latih.py. tanpa_penebak=True: seperti di aplikasi."""
    if nama == "resnet50":
        model = models.resnet50()
        model.fc = nn.Identity() if tanpa_penebak else nn.Linear(model.fc.in_features, jumlah_class)
    else:
        model = models.vgg16()
        akhir = model.classifier[6]
        model.classifier[6] = (
            nn.Identity() if tanpa_penebak else nn.Linear(akhir.in_features, jumlah_class)
        )

    return model.eval()
    # buat_struktur("resnet50", 212)                      -> keluaran 212 angka (menebak class)
    # buat_struktur("resnet50", 212, tanpa_penebak=True)  -> keluaran 2048 angka (embedding)


# Mengubah bentuk tensor PyTorch [batch, saluran, tinggi, lebar] menjadi teks "tinggi×lebar×saluran".
def teks_bentuk(tensor):
    """[1, 64, 32, 32] -> "32×32×64". Tensor datar [1, 212] -> "212"."""
    bentuk = list(tensor.shape[1:])  # buang dimensi batch

    if len(bentuk) == 3:
        saluran, tinggi, lebar = bentuk
        return f"{tinggi}×{lebar}×{saluran}"

    return "×".join(str(b) for b in bentuk)
    # teks_bentuk(torch.zeros(1, 3, 128, 128)) -> "128×128×3"
    # teks_bentuk(torch.zeros(1, 2048))        -> "2048"


# Menghitung jumlah perkalian-penjumlahan (MAC) satu layer: ukuran kerja untuk satu citra.
def hitung_mac(layer, keluaran):
    """Hanya Conv2d dan Linear yang dihitung; layer lain nilainya kecil sekali."""
    if isinstance(layer, nn.Conv2d):
        per_titik = (
            (layer.in_channels // layer.groups) * layer.kernel_size[0] * layer.kernel_size[1]
        )
        return keluaran[0].numel() * per_titik

    if isinstance(layer, nn.Linear):
        return layer.in_features * layer.out_features

    return 0
    # Conv2d 3->64 kernel 7x7 dengan keluaran 64x64x64: 64*64*64 * (3*7*7) = 38.535.168


# Menjalankan satu citra 128x128x3 lewat model dan mencatat setiap layer (urutan jalannya).
def catat_layer(model):
    """Daftar layer: nama, tipe, bentuk output, jumlah parameter, dan MAC."""
    baris = []
    pasang = []
    nama_layer = {layer: nama for nama, layer in model.named_modules()}

    def catat(layer, masukan, keluaran):
        baris.append(
            {
                "nama": nama_layer[layer],
                "tipe": type(layer).__name__,
                "bentuk": teks_bentuk(keluaran),
                "parameter": sum(p.numel() for p in layer.parameters(recurse=False)),
                "mac": hitung_mac(layer, keluaran),
                "ringkas": isinstance(layer, LAYER_RINGKAS),
            }
        )

    for layer in model.modules():
        if not list(layer.children()):  # hanya layer paling dalam (bukan blok pembungkus)
            pasang.append(layer.register_forward_hook(catat))

    with torch.no_grad():
        model(torch.zeros(UKURAN_CITRA))

    for p in pasang:
        p.remove()

    return baris
    # [{"nama": "conv1", "tipe": "Conv2d", "bentuk": "64×64×64", "parameter": 9408, ...},
    #  {"nama": "bn1", "tipe": "BatchNorm2d", "bentuk": "64×64×64", "parameter": 128, ...}, ...]


# Mencetak tabel layer satu model beserta total parameternya.
def cetak_layer(nama, baris, jumlah_class, ringkas):
    """Tabel: no, nama layer, tipe, bentuk output, jumlah parameter."""
    tampil = [b for b in baris if b["ringkas"]] if ringkas else baris
    lebar_nama = max(len(b["nama"]) for b in tampil)
    lebar_tipe = max(len(b["tipe"]) for b in tampil)
    lebar_bentuk = 14
    garis = "-" * (5 + lebar_nama + lebar_tipe + lebar_bentuk + 14 + 8)

    print(f"\n{'=' * len(garis)}")
    print(
        f"LAYER {JUDUL[nama].upper()}  (input 1 citra 128×128×3, lapisan penebak {jumlah_class} class)"
    )
    print("=" * len(garis))
    print(
        f"{'No':>4} {'Layer':<{lebar_nama}} {'Tipe':<{lebar_tipe}} {'Output':<{lebar_bentuk}} {'Parameter':>12}"
    )
    print(garis)
    print(
        f"{'':>4} {'input':<{lebar_nama}} {'':<{lebar_tipe}} {'128×128×3':<{lebar_bentuk}} {'0':>12}"
    )

    for nomor, b in enumerate(tampil, start=1):
        print(
            f"{nomor:>4} {b['nama']:<{lebar_nama}} {b['tipe']:<{lebar_tipe}} "
            f"{b['bentuk']:<{lebar_bentuk}} {angka(b['parameter']):>12}"
        )

    print(garis)
    print(f"Jumlah layer yang dijalankan : {len(baris)} (tampil {len(tampil)})")
    print(f"Total parameter              : {angka(sum(b['parameter'] for b in baris))}")
    print(f"Total MAC per citra          : {angka(sum(b['mac'] for b in baris))}")
    # Total di bawah tabel selalu dari seluruh layer, walaupun tabel diringkas (--ringkas)


# Mengukur rata-rata waktu proses satu citra lewat model (ms), tanpa lapisan penebak class.
def ukur_waktu_ms(model, ulang=50):
    """Pemanasan 10 kali, lalu rata-rata dari `ulang` kali jalan."""
    model = model.to(PERANGKAT)
    citra = torch.zeros(UKURAN_CITRA).to(PERANGKAT)

    with torch.no_grad():
        for _ in range(10):  # pemanasan: proses pertama selalu lebih lambat
            model(citra)

        if PERANGKAT == "cuda":
            torch.cuda.synchronize()  # tunggu GPU selesai sebelum mulai menghitung waktu

        mulai = time.perf_counter()
        for _ in range(ulang):
            model(citra)

        if PERANGKAT == "cuda":
            torch.cuda.synchronize()

    return 1000 * (time.perf_counter() - mulai) / ulang
    # 12.7 (ResNet50 di GPU) atau 48.3 (di CPU)


# Membaca satu berkas JSON di folder hasil/.
def baca_json(nama_berkas):
    with open(FOLDER_HASIL / nama_berkas) as f:
        return json.load(f)


# Mengumpulkan semua angka satu model: dari hasil training, pencocokan, dan pengukuran.
def kumpulkan(nama):
    """Angka ResNet50 atau VGG16 dalam satu kamus."""
    hasil = baca_json(f"{nama}_hasil.json")
    cocok = baca_json(f"pencocokan_{nama}.json")["uji"]

    with open(FOLDER_HASIL / f"{nama}_riwayat.csv") as f:
        riwayat = list(csv.DictReader(f))

    jumlah_epoch = len(riwayat)  # epoch yang benar-benar dijalankan (bisa kurang dari maksimal)
    validasi = [float(b["akurasi_validasi"]) for b in riwayat]
    epoch_terbaik = validasi.index(max(validasi)) + 1  # epoch yang bobotnya disimpan

    kelas = hasil["jumlah_class"]
    lengkap = buat_struktur(nama, kelas)
    embedding = buat_struktur(nama, kelas, tanpa_penebak=True)
    mac = sum(b["mac"] for b in catat_layer(embedding))

    return {
        "parameter_latih": hasil["jumlah_bobot"],
        "parameter_embedding": sum(p.numel() for p in embedding.parameters()),
        "mac": mac,
        "ukuran_mb": hasil["ukuran_file_mb"],
        "waktu_latih": hasil["waktu_latih_detik"],
        "teks_epoch": f"{jumlah_epoch} (terbaik {epoch_terbaik})",
        "waktu_per_epoch": hasil["waktu_latih_detik"] / jumlah_epoch,
        "waktu_inferensi_ms": ukur_waktu_ms(embedding),
        "akurasi_class": hasil["akurasi_uji"],
        "eer": cocok["eer"],
        "rank1": cocok["rank1"],
        "lengkap": lengkap,
    }
    # {"parameter_latih": 23942420, "parameter_embedding": 23507904, "mac": 1090000000,
    #  "ukuran_mb": 96.1, "waktu_latih": 449.3, "teks_epoch": "15 (terbaik 14)", "waktu_inferensi_ms": 12.7,
    #  "akurasi_class": 0.9336, "eer": 0.0437, "rank1": 0.9108, ...}


# Membuat angka Gabungan: ResNet50 dan VGG16 dijalankan bersama, jadi ukuran dan waktunya dijumlah.
def gabungkan(resnet, vgg):
    """Angka Gabungan. Gabungan tidak dilatih sendiri, jadi tidak punya akurasi tebak class."""
    cocok = baca_json("pencocokan_gabungan.json")["uji"]
    jumlah = lambda kunci: resnet[kunci] + vgg[kunci]

    return {
        "parameter_latih": jumlah("parameter_latih"),
        "parameter_embedding": jumlah("parameter_embedding"),
        "mac": jumlah("mac"),
        "ukuran_mb": round(jumlah("ukuran_mb"), 1),
        "waktu_latih": jumlah("waktu_latih"),
        "teks_epoch": f"{resnet['teks_epoch'].split()[0]} + {vgg['teks_epoch'].split()[0]}",
        "waktu_per_epoch": jumlah("waktu_per_epoch"),
        "waktu_inferensi_ms": jumlah("waktu_inferensi_ms"),
        "akurasi_class": None,
        "eer": cocok["eer"],
        "rank1": cocok["rank1"],
    }
    # Gabungan: waktu latih = waktu ResNet50 + waktu VGG16 (keduanya harus dilatih)


# Mencetak tabel perbandingan: satu baris per ukuran, satu kolom per model.
def cetak_perbandingan(data):
    """Baris = ukuran yang dibandingkan, kolom = ResNet50, VGG16, Gabungan."""
    urutan = ["resnet50", "vgg16", "gabungan"]
    persen = lambda x: "-" if x is None else f"{angka(100 * x, 1)}%"

    baris = [
        ("Parameter saat training", lambda d: angka(d["parameter_latih"])),
        ("Parameter saat dipakai (embedding)", lambda d: angka(d["parameter_embedding"])),
        ("MAC per citra 128×128×3 (juta)", lambda d: angka(d["mac"] / 1e6)),
        ("Ukuran file model (MB)", lambda d: angka(d["ukuran_mb"], 1)),
        ("Total waktu latih", lambda d: teks_menit(d["waktu_latih"])),
        ("Epoch dijalankan (epoch terbaik)", lambda d: d["teks_epoch"]),
        ("Waktu latih per epoch", lambda d: f"{angka(d['waktu_per_epoch'], 1)} detik"),
        ("Waktu proses 1 citra (ms)", lambda d: angka(d["waktu_inferensi_ms"], 1)),
        ("Akurasi tebak class (uji)", lambda d: persen(d["akurasi_class"])),
        ("EER pencocokan (uji), makin kecil makin baik", lambda d: persen(d["eer"])),
        ("Rank-1 pencocokan (uji)", lambda d: persen(d["rank1"])),
    ]

    lebar_label = max(len(label) for label, _ in baris)
    lebar_kolom = 22
    garis = "-" * (lebar_label + 3 * (lebar_kolom + 2))

    print(f"\n{'=' * len(garis)}")
    print(
        f"PERBANDINGAN MODEL  (waktu proses diukur di {PERANGKAT.upper()}, 1 citra per kali jalan)"
    )
    print("=" * len(garis))
    print(f"{'':<{lebar_label}}" + "".join(f"  {JUDUL[n]:>{lebar_kolom}}" for n in urutan))
    print(garis)

    for label, ambil in baris:
        print(
            f"{label:<{lebar_label}}"
            + "".join(f"  {ambil(data[n]):>{lebar_kolom}}" for n in urutan)
        )

    print(garis)
    print(
        "Gabungan tidak dilatih sendiri: parameter, ukuran, waktu latih, waktu per epoch, dan waktu"
    )
    print(
        "proses = jumlah ResNet50 + VGG16. Akurasi tebak class hanya ada untuk model yang dilatih."
    )


# Mencetak perbandingan training tanpa dan dengan early stopping (butuh hasil/tanpa_early_stopping/).
def cetak_early_stopping():
    """Per model: epoch, waktu latih, dan akurasi sebelum dan sesudah early stopping."""
    lama_dir = FOLDER_HASIL / "tanpa_early_stopping"
    if not lama_dir.exists():
        return

    def baca(nama, folder):
        with open(folder / f"{nama}_hasil.json") as f:
            hasil = json.load(f)
        with open(folder / f"{nama}_riwayat.csv") as f:
            validasi = [float(b["akurasi_validasi"]) for b in csv.DictReader(f)]

        hasil["epoch_dijalankan"] = len(validasi)
        hasil["epoch_terbaik"] = validasi.index(max(validasi)) + 1
        return hasil

    persen = lambda x: f"{angka(100 * x, 1)}%"
    garis = "-" * 104

    print(f"\n{'=' * 104}")
    print("EARLY STOPPING  (tanpa = training sebelumnya, 15 epoch; dengan = training baru)")
    print("=" * 104)
    print(
        f"{'':<34}"
        + "".join(f"  {JUDUL[n] + ' ' + k:>16}" for n in NAMA_MODEL for k in ("tanpa", "dengan"))
    )
    print(garis)

    pasang = {n: (baca(n, lama_dir), baca(n, FOLDER_HASIL)) for n in NAMA_MODEL}
    baris = [
        ("Epoch maksimal", lambda h: str(h.get("epoch_maksimal", h["epoch_dijalankan"]))),
        ("Epoch dijalankan", lambda h: str(h["epoch_dijalankan"])),
        ("Epoch terbaik (disimpan)", lambda h: str(h["epoch_terbaik"])),
        ("Berhenti lebih awal", lambda h: "ya" if h.get("berhenti_lebih_awal") else "tidak"),
        ("Total waktu latih (menit)", lambda h: angka(h["waktu_latih_detik"] / 60, 1)),
        ("Akurasi validasi terbaik", lambda h: persen(h["akurasi_validasi_terbaik"])),
        ("Akurasi uji", lambda h: persen(h["akurasi_uji"])),
    ]

    for label, ambil in baris:
        isi = "".join(f"  {ambil(h):>16}" for n in NAMA_MODEL for h in pasang[n])
        print(f"{label:<34}{isi}")

    print(garis)
    for n in NAMA_MODEL:
        lama, baru = pasang[n]
        selisih = (baru["waktu_latih_detik"] - lama["waktu_latih_detik"]) / 60
        print(
            f"{JUDUL[n]}: epoch {lama['epoch_dijalankan']} -> {baru['epoch_dijalankan']}, "
            f"waktu latih {'+' if selisih >= 0 else '-'}{angka(abs(selisih), 1)} menit, akurasi uji "
            f"{persen(lama['akurasi_uji'])} -> {persen(baru['akurasi_uji'])}."
        )


# Menyusun analisis singkat dari angka di tabel, supaya kalimatnya selalu cocok dengan datanya.
def cetak_analisis(data):
    """Kalimat perbandingan: akurasi, pencocokan, ukuran, waktu latih, dan waktu proses."""
    r, v, g = data["resnet50"], data["vgg16"], data["gabungan"]
    persen = lambda x: f"{angka(100 * x, 1)}%"
    kali = lambda besar, kecil: f"{angka(besar / kecil, 1)} kali"

    print("\nANALISIS")
    print("--------")

    if r["akurasi_class"] == v["akurasi_class"]:
        print(f"1. Menebak class: ResNet50 dan VGG16 sama ({persen(r['akurasi_class'])}).")
    else:
        lebih = "ResNet50" if r["akurasi_class"] > v["akurasi_class"] else "VGG16"
        print(
            f"1. Menebak class: {lebih} lebih akurat "
            f"(ResNet50 {persen(r['akurasi_class'])}, VGG16 {persen(v['akurasi_class'])})."
        )

    terbaik = min(("resnet50", "vgg16", "gabungan"), key=lambda n: data[n]["eer"])
    rank_terbaik = max(("resnet50", "vgg16", "gabungan"), key=lambda n: data[n]["rank1"])
    print(
        f"2. Pencocokan (yang dipakai aplikasi): EER terkecil {JUDUL[terbaik]} "
        f"({persen(data[terbaik]['eer'])}), Rank-1 tertinggi {JUDUL[rank_terbaik]} "
        f"({persen(data[rank_terbaik]['rank1'])}). EER ResNet50, VGG16, Gabungan: "
        f"{persen(r['eer'])}, {persen(v['eer'])}, {persen(g['eer'])}."
    )

    print(
        f"3. Ukuran: VGG16 punya {kali(v['parameter_embedding'], r['parameter_embedding'])} lebih banyak "
        f"parameter, file {kali(v['ukuran_mb'], r['ukuran_mb'])} lebih besar, dan butuh "
        f"{kali(v['mac'], r['mac'])} lebih banyak perhitungan (MAC) dari ResNet50."
    )

    print(
        f"4. Waktu latih: VGG16 {kali(v['waktu_latih'], r['waktu_latih'])} lebih lama dari ResNet50 "
        f"({angka(v['waktu_latih'] / 60, 1)} vs {angka(r['waktu_latih'] / 60, 1)} menit). "
        f"Melatih keduanya untuk Gabungan butuh {angka(g['waktu_latih'] / 60, 1)} menit."
    )

    cepat = "ResNet50" if r["waktu_inferensi_ms"] < v["waktu_inferensi_ms"] else "VGG16"
    print(
        f"5. Waktu proses 1 citra: ResNet50 {angka(r['waktu_inferensi_ms'], 1)} ms, "
        f"VGG16 {angka(v['waktu_inferensi_ms'], 1)} ms, "
        f"Gabungan {angka(g['waktu_inferensi_ms'], 1)} ms ({cepat} paling cepat). "
        "Waktu ini tidak selalu searah dengan jumlah perhitungan: ResNet50 punya banyak layer "
        "kecil yang jalan berurutan, sedangkan VGG16 sedikit layer tetapi besar."
    )

    if terbaik == "gabungan" and rank_terbaik == "gabungan":
        kalimat = "Gabungan paling akurat untuk mengenali orang"
    else:
        kalimat = (
            f"Gabungan tidak selalu paling akurat (EER terkecil {JUDUL[terbaik]}, "
            f"Rank-1 tertinggi {JUDUL[rank_terbaik]})"
        )
    print(
        f"6. Pertimbangan: {kalimat}, tetapi ukuran, waktu latih, dan waktu prosesnya yang paling "
        "besar karena memakai dua model. Pilih model dengan menimbang akurasi terhadap biaya itu."
    )


# Menjalankan semuanya: tabel layer, tabel perbandingan, lalu analisis.
def main():
    # Terminal Windows sering memakai kode huruf lama yang tidak punya tanda ×
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="Bandingkan ResNet50, VGG16, dan Gabungan.")
    parser.add_argument(
        "--ringkas", action="store_true", help="tabel layer: hanya Conv, Linear, pooling"
    )
    parser.add_argument("--tanpa-layer", action="store_true", help="lewati tabel layer")
    args = parser.parse_args()

    torch.set_grad_enabled(False)  # kita hanya mengukur, tidak melatih
    data = {nama: kumpulkan(nama) for nama in NAMA_MODEL}

    if not args.tanpa_layer:
        for nama in NAMA_MODEL:
            kelas = baca_json(f"{nama}_hasil.json")["jumlah_class"]
            cetak_layer(nama, catat_layer(data[nama]["lengkap"]), kelas, args.ringkas)

    data["gabungan"] = gabungkan(data["resnet50"], data["vgg16"])
    cetak_perbandingan(data)
    cetak_early_stopping()
    cetak_analisis(data)


if __name__ == "__main__":
    main()
