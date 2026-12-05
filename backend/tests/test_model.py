"""Tes model sungguhan. Dilewati kalau file model belum ada (training belum dijalankan)."""

from pathlib import Path

import numpy as np
import pytest

import model

ROI_CONTOH = np.load(Path(__file__).parent / "fixtures" / "roi_test.npy")

pytestmark = pytest.mark.skipif(not model.model_siap(), reason="file model belum ada")


def test_embedding_panjang_satu():
    e = np.array(model.buat_embedding(ROI_CONTOH))
    panjang = 2048 if model.NAMA_MODEL == "resnet50" else 4096
    assert e.shape == (panjang,)
    assert abs(np.linalg.norm(e) - 1) < 1e-4


def test_embedding_konsisten_dan_membedakan():
    a = np.array(model.buat_embedding(ROI_CONTOH))
    b = np.array(model.buat_embedding(ROI_CONTOH))
    c = np.array(model.buat_embedding(np.flipud(ROI_CONTOH).copy()))
    assert np.allclose(a, b, atol=1e-5)  # gambar sama -> embedding sama
    assert 1 - a @ c > 0.01  # gambar berbeda -> embedding berbeda
