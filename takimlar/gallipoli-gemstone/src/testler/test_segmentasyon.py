"""Segmentasyon sınıfının ön/son işleme ve sahte modelle uçtan uca testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ayarlar import GIRIS_G, GIRIS_Y, ORTALAMA, SAPMA
from src.segmentasyon import CPU, Segmentasyon, varsayilan_model_bul


def test_on_isleme_sekil_ve_normalizasyon() -> None:
    # Tek renkli BGR görüntü: B=0, G=128, R=255
    goruntu = np.zeros((480, 640, 3), np.uint8)
    goruntu[..., 1], goruntu[..., 2] = 128, 255
    x = Segmentasyon.on_isle(goruntu)
    assert x.shape == (1, 3, GIRIS_Y, GIRIS_G) and x.dtype == np.float32
    beklenen = (np.array([255, 128, 0], np.float32) / 255 - ORTALAMA) / SAPMA  # RGB sırası
    np.testing.assert_allclose(x[0, :, 10, 10], beklenen, rtol=1e-5)


def test_son_isleme_argmax_ve_logits() -> None:
    sinif = np.zeros((1, 1, 2, 2), np.int64)
    sinif[0, 0] = [[0, 1], [2, 3]]
    harita = Segmentasyon.son_isle(sinif, (4, 6))
    assert harita.shape == (4, 6) and harita.dtype == np.uint8
    # En yakın komşu: sol üst çeyrek 0, sağ alt çeyrek 3
    assert harita[0, 0] == 0 and harita[3, 5] == 3 and harita[0, 5] == 1 and harita[3, 0] == 2

    logits = np.zeros((1, 6, 2, 2), np.float32)
    logits[0, 4, 1, 1] = 5.0
    harita = Segmentasyon.son_isle(logits, None)
    assert harita.tolist() == [[0, 0], [0, 4]]


@pytest.mark.parametrize("tur", ["argmax", "logits"])
def test_sahte_modelle_tahmin(sahte_modeller: dict[str, Path], tur: str) -> None:
    seg = Segmentasyon(sahte_modeller[tur], tidl_artifact_dizini=None)
    assert seg.saglayici == CPU
    goruntu = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    harita = seg.tahmin(goruntu)
    assert harita.shape == (480, 640) and harita.dtype == np.uint8
    assert harita.max() < 6


def test_iki_tur_ayni_sonucu_verir(sahte_modeller: dict[str, Path]) -> None:
    goruntu = np.random.default_rng(2).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    a = Segmentasyon(sahte_modeller["argmax"], None).tahmin(goruntu)
    b = Segmentasyon(sahte_modeller["logits"], None).tahmin(goruntu)
    assert np.array_equal(a, b)


def test_bos_artifact_klasorunde_cpu(sahte_modeller: dict[str, Path], tmp_path: Path) -> None:
    seg = Segmentasyon(sahte_modeller["argmax"], tidl_artifact_dizini=tmp_path)  # boş klasör
    assert seg.saglayicilar == [CPU]


def test_model_bulma(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        varsayilan_model_bul(tmp_path)
    (tmp_path / "sahte_seg_argmax.onnx").write_bytes(b"x")
    assert varsayilan_model_bul(tmp_path) == (tmp_path / "sahte_seg_argmax.onnx", True)
    (tmp_path / "seg_argmax.onnx").write_bytes(b"x")
    assert varsayilan_model_bul(tmp_path) == (tmp_path / "seg_argmax.onnx", False)
