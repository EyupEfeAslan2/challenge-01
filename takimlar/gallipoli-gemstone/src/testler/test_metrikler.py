"""Metriklerin elle hesaplanmış, bilinen sonuçlarla testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.geometri import kuaterniyondan_matris, matristen_kuaterniyon, tum_oku, tum_yaz, poz_matrisi
from src.metrikler import (
    ate, ate_dosyadan, karisiklik_matrisi, miou, piksel_dogrulugu, sinif_iou, umeyama_hizala, zaman_eslestir,
)


def rastgele_donme(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    return kuaterniyondan_matris(q / np.linalg.norm(q))


# --------------------------------------------------------------------------- segmentasyon


def test_karisiklik_matrisi_elle() -> None:
    gercek = np.array([[0, 0, 1], [1, 2, 255]])
    tahmin = np.array([[0, 1, 1], [1, 0, 2]])  # 255'in karşılığı (2) sayılmamalı
    km = karisiklik_matrisi(gercek, tahmin, 3)
    assert km.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_iou_miou_dogruluk_elle() -> None:
    km = np.array([[1, 1, 0], [0, 2, 0], [1, 0, 0]])
    # sınıf 0: 1 / (2 + 2 - 1) = 1/3, sınıf 1: 2 / (2 + 3 - 2) = 2/3, sınıf 2: 0 / (1 + 0 - 0) = 0
    np.testing.assert_allclose(sinif_iou(km), [1 / 3, 2 / 3, 0.0])
    assert miou(km) == pytest.approx(1 / 3)
    assert piksel_dogrulugu(km) == pytest.approx(3 / 5)


def test_gercekte_olmayan_sinif_ortalamaya_girmez() -> None:
    gercek = np.array([0, 0, 1, 1])
    tahmin = np.array([0, 0, 1, 2])  # sınıf 2 yalnızca tahminde var
    km = karisiklik_matrisi(gercek, tahmin, 4)
    iou = sinif_iou(km)
    assert iou[0] == 1.0 and iou[1] == 0.5
    assert np.isnan(iou[2]) and np.isnan(iou[3])
    assert miou(km) == pytest.approx(0.75)  # (1 + 0.5) / 2; 6 sınıfa bölünseydi 0.25 olurdu


def test_mukemmel_tahmin_ve_bos_maske() -> None:
    m = np.random.default_rng(0).integers(0, 6, (20, 30))
    assert miou(karisiklik_matrisi(m, m, 6)) == 1.0
    km = karisiklik_matrisi(np.full((4, 4), 255), np.zeros((4, 4), int), 6)
    assert km.sum() == 0 and miou(km) == 0.0 and piksel_dogrulugu(km) == 0.0


def test_gecersiz_degerler_hata_verir() -> None:
    with pytest.raises(ValueError):
        karisiklik_matrisi(np.array([7]), np.array([0]), 6)
    with pytest.raises(ValueError):
        karisiklik_matrisi(np.array([0]), np.array([9]), 6)
    with pytest.raises(ValueError):
        karisiklik_matrisi(np.zeros((2, 2)), np.zeros((2, 3)), 6)


# --------------------------------------------------------------------------- geometri


def test_kuaterniyon_gidis_donus() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        R = rastgele_donme(rng)
        np.testing.assert_allclose(kuaterniyondan_matris(matristen_kuaterniyon(R)), R, atol=1e-10)
    # z ekseni etrafında 90 derece
    np.testing.assert_allclose(kuaterniyondan_matris([0, 0, np.sqrt(0.5), np.sqrt(0.5)]),
                               [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_tum_yaz_oku(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    T = np.stack([poz_matrisi(rastgele_donme(rng), rng.standard_normal(3)) for _ in range(5)])
    tum_yaz(tmp_path / "p.txt", np.arange(5) * 0.1, T)
    z, p = tum_oku(tmp_path / "p.txt")
    np.testing.assert_allclose(z, np.arange(5) * 0.1)
    np.testing.assert_allclose(p[:, :3], T[:, :3, 3], atol=1e-6)
    np.testing.assert_allclose(kuaterniyondan_matris(p[:, 3:]), T[:, :3, :3], atol=1e-5)


# --------------------------------------------------------------------------- ATE


def test_zaman_eslestirme_bilinen() -> None:
    a = np.array([0.00, 0.10, 0.20, 0.30, 0.40])
    b = np.array([0.005, 0.098, 0.25, 0.301, 0.90])
    # 0.20 için en yakın 0.25 (fark 0.05) eşik dışında; 0.40'ın eşi yok
    assert zaman_eslestir(a, b, 0.02).tolist() == [[0, 0], [1, 1], [3, 3]]


def test_zaman_eslestirme_bir_damga_bir_kez() -> None:
    a = np.array([1.000, 1.004])
    b = np.array([1.003])
    # b yalnızca daha yakın olan a[1] ile eşleşmeli
    assert zaman_eslestir(a, b, 0.02).tolist() == [[1, 0]]
    # ofset: b + 0.5 ile eşleştirme
    assert zaman_eslestir(np.array([1.5]), np.array([1.0]), 0.02, ofset=0.5).tolist() == [[0, 0]]


def test_umeyama_bilinen_donusumu_bulur() -> None:
    rng = np.random.default_rng(3)
    P = rng.standard_normal((100, 3))
    R0, t0 = rastgele_donme(rng), rng.standard_normal(3)
    Q = P @ R0.T + t0
    R, t, s = umeyama_hizala(P, Q)
    np.testing.assert_allclose(R, R0, atol=1e-10)
    np.testing.assert_allclose(t, t0, atol=1e-10)
    assert s == 1.0
    R, t, s = umeyama_hizala(P, 2.5 * Q, olcekli=True)
    assert s == pytest.approx(2.5)


def test_umeyama_yansima_uretmez() -> None:
    P = np.random.default_rng(4).standard_normal((50, 3))
    R, _, _ = umeyama_hizala(P, P * np.array([1, 1, -1]))  # ayna görüntüsü
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_ate_donusturulmus_yorunge_sifir() -> None:
    rng = np.random.default_rng(5)
    gercek = np.cumsum(rng.standard_normal((60, 3)) * 0.1, axis=0)
    tahmin = (gercek - 3.0) @ rastgele_donme(rng).T
    assert ate(tahmin, gercek).rmse == pytest.approx(0.0, abs=1e-9)


def test_ate_olceksiz_bilinen_deger() -> None:
    # Tahmin ±1, gerçek ±2: ölçeksiz hizalamada en iyi R = I, t = 0 ve her noktada hata 1 -> RMSE 1.
    tahmin = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
    sonuc = ate(tahmin, 2 * tahmin)
    assert sonuc.rmse == pytest.approx(1.0) and sonuc.eslesen == 4
    assert ate(tahmin, 2 * tahmin, olcekli=True).rmse == pytest.approx(0.0, abs=1e-12)


def test_ate_dosyadan(tmp_path: Path) -> None:
    # Gerçek ve tahmin yörüngesi, 1 cm sabit kayma + 5 ms zaman farkı -> RMSE 0
    z = np.arange(20) * 0.1
    T = np.stack([poz_matrisi(np.eye(3), [0.1 * i, 0.05 * i * i, 0.0]) for i in range(20)])
    tum_yaz(tmp_path / "gt.txt", z, T)
    T2 = T.copy()
    T2[:, :3, 3] += 0.01
    tum_yaz(tmp_path / "tahmin.txt", z + 0.005, T2)
    sonuc = ate_dosyadan(tmp_path / "gt.txt", tmp_path / "tahmin.txt")
    assert sonuc.eslesen == 20 and sonuc.rmse == pytest.approx(0.0, abs=1e-5)
