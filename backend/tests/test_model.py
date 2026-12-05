"""Tes model sungguhan. Model yang file-nya belum ada (training belum dijalankan) dilewati."""

from pathlib import Path

import numpy as np
import pytest

import model

ROI_CONTOH = np.load(Path(__file__).parent / "fixtures" / "roi_test.npy")
PANJANG_EMBEDDING = {"resnet50": 2048, "vgg16": 4096}


@pytest.mark.parametrize("nama", model.SEMUA_MODEL)
def test_embedding(nama):
    if nama not in model.model_tersedia():
        pytest.skip(f"file model/{nama}.pt belum ada")
    y, x = np.mgrid[0:128, 0:128]
    garis_miring = (200 - 60 * ((x + y) % 16 < 2)).astype(np.uint8)  # pola yang jelas bukan telapak

    a = np.array(model.buat_embedding(ROI_CONTOH, nama))
    b = np.array(model.buat_embedding(ROI_CONTOH, nama))
    c = np.array(model.buat_embedding(garis_miring, nama))
    assert a.shape == (PANJANG_EMBEDDING[nama],)
    assert abs(np.linalg.norm(a) - 1) < 1e-4  # panjang vektor 1
    assert np.allclose(a, b, atol=1e-5)  # gambar sama -> embedding sama
    assert 1 - a @ c > 0.3  # gambar yang jelas berbeda -> embedding jauh
