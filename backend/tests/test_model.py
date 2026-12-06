"""Tes model sungguhan. Model yang file-nya belum ada (training belum dijalankan) dilewati."""

from pathlib import Path

import numpy as np
import pytest

import model

ROI_CONTOH = np.load(Path(__file__).parent / "fixtures" / "roi_test.npy")
_y, _x = np.mgrid[0:128, 0:128]
GARIS_MIRING = (200 - 60 * ((_x + _y) % 16 < 2)).astype(np.uint8)  # pola yang jelas bukan telapak
PANJANG_EMBEDDING = {"resnet50": 2048, "vgg16": 4096, "gabungan": 2048 + 4096}


@pytest.mark.parametrize("nama", model.SEMUA_MODEL)
def test_embedding(nama):
    if nama not in model.model_tersedia():
        pytest.skip(f"file model/{nama}.pt belum ada")
    a = np.array(model.buat_embedding(ROI_CONTOH, nama))
    b = np.array(model.buat_embedding(ROI_CONTOH, nama))
    c = np.array(model.buat_embedding(GARIS_MIRING, nama))
    assert a.shape == (PANJANG_EMBEDDING[nama],)
    assert abs(np.linalg.norm(a) - 1) < 1e-4  # panjang vektor 1
    assert np.allclose(a, b, atol=1e-5)  # gambar sama -> embedding sama
    assert 1 - a @ c > 0.3  # gambar yang jelas berbeda -> embedding jauh


def test_jarak_gabungan_adalah_rata_rata():
    if "gabungan" not in model.model_tersedia():
        pytest.skip("file model resnet50 dan vgg16 belum lengkap")

    def jarak(nama):
        a = np.array(model.buat_embedding(ROI_CONTOH, nama))
        b = np.array(model.buat_embedding(GARIS_MIRING, nama))
        return 1 - a @ b

    rata_rata = (jarak("resnet50") + jarak("vgg16")) / 2
    assert jarak("gabungan") == pytest.approx(rata_rata, abs=1e-5)
