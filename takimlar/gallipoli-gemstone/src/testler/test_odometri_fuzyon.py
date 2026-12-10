"""Odometri ve füzyonun bilinen pozlu sentetik sahnede testleri."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.ayarlar import ZEMIN
from src.fuzyon import BILINMEYEN, BOS, DOLU, FuzyonAyar, SemantikHarita, _ac, _paketle
from src.metrikler import ate
from src.odometri import Odometri, OdometriAyar
from src.testler.sahne import IC, poz, render
from src.veri import IcParametreler


def donme_hatasi_derece(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


def test_sahne_derinligi_dogru() -> None:
    _, derinlik, sinif = render(np.eye(4))
    assert derinlik[119, 160] == pytest.approx(3.0, abs=1e-3)  # karşı duvar z = 3
    assert sinif[-1, 160] == ZEMIN and sinif[0, 160] == 1


def test_iki_kare_bilinen_goreli_poz() -> None:
    odo = Odometri(IC, OdometriAyar(olcek=1.0))
    gercek = poz(3.0, 0.05, 0.0, 0.10)
    for T in (np.eye(4), gercek):
        renk, derinlik, _ = render(T)
        sonuc = odo.isle(renk, derinlik)
    assert sonuc.basarili and sonuc.inlier > 50
    assert np.linalg.norm(sonuc.poz[:3, 3] - gercek[:3, 3]) < 0.01  # 1 cm
    assert donme_hatasi_derece(sonuc.poz[:3, :3], gercek[:3, :3]) < 0.5


def test_yorunge_ate_kucuk() -> None:
    odo = Odometri(IC, OdometriAyar(olcek=1.0))
    gercekler, tahminler = [], []
    for i in range(12):
        T = poz(1.5 * i, 0.03 * i, 0.0, 0.06 * i)
        renk, derinlik, _ = render(T)
        sonuc = odo.isle(renk, derinlik)
        assert sonuc.basarili
        gercekler.append(T[:3, 3])
        tahminler.append(sonuc.poz[:3, 3])
    assert ate(np.array(tahminler), np.array(gercekler)).rmse < 0.02


def test_dokusuz_karede_poz_korunur() -> None:
    odo = Odometri(IC, OdometriAyar(olcek=1.0))
    renk, derinlik, _ = render(np.eye(4))
    odo.isle(renk, derinlik)
    sonuc = odo.isle(np.zeros_like(renk), derinlik)
    assert not sonuc.basarili and odo.kayip_sayisi == 1
    np.testing.assert_array_equal(sonuc.poz, np.eye(4))


def test_kucultulmus_cozunurluk() -> None:
    ic2 = IcParametreler(600.0, 600.0, 319.5, 239.5, 640, 480)
    odo = Odometri(ic2, OdometriAyar(olcek=0.5))
    gercek = poz(2.0, 0.04, 0.0, 0.05)
    for T in (np.eye(4), gercek):
        renk, derinlik, _ = render(T, ic2)
        sonuc = odo.isle(renk, derinlik)
    assert np.linalg.norm(sonuc.poz[:3, 3] - gercek[:3, 3]) < 0.02


# --------------------------------------------------------------------------- füzyon


def test_anahtar_paketleme_gidis_donus() -> None:
    ijk = np.array([[0, 0, 0], [-5, 7, 123], [-1000, 999, -3]])
    np.testing.assert_array_equal(_ac(_paketle(ijk)), ijk)


def test_fuzyon_bilinen_pozla() -> None:
    harita = SemantikHarita(FuzyonAyar(adim_px=2, en_fazla_derinlik=5.0))
    T = poz(0.0, 0.0, 0.0, 0.0)
    _, derinlik, sinif = render(T)
    harita.isle(derinlik, sinif, IC, T)
    harita.isle(derinlik, sinif, IC, T)  # aynı kare iki kez: oy sayıları ikiye katlanır, voksel sayısı değişmez
    n = len(harita)
    harita.isle(derinlik, sinif, IC, T)
    assert len(harita) == n and n > 100
    merkez, s = harita.vokseller()
    # Zemin vokselleri y ≈ 1.0 düzleminde, duvar vokselleri z ≈ 3'te
    assert np.all(np.abs(merkez[s == ZEMIN, 1] - 1.0) <= 0.05)
    karsi = merkez[(s == 1) & (merkez[:, 2] > 2.9)]
    assert len(karsi) > 0 and np.all(np.abs(karsi[:, 2] - 3.0) <= 0.05)

    grid, meta = harita.occupancy_grid()
    assert meta["zemin_y_m"] == pytest.approx(1.025, abs=0.05)
    assert (grid == BOS).any() and (grid == DOLU).any()
    # Karşı duvar (z ≈ 3) dolu, kamera önündeki zemin boş olmalı
    z_satir = lambda z: int(np.floor(z / 0.05)) - int(round(meta["orijin_xz_m"][1] / 0.05))
    x_sutun = lambda x: int(np.floor(x / 0.05)) - int(round(meta["orijin_xz_m"][0] / 0.05))
    # Duvar z = 3.00 sınırında; hangi voksele düştüğü yuvarlamaya bağlı, iki komşu satıra bak
    assert (grid[z_satir(2.95):z_satir(3.05) + 1, x_sutun(0.0)] == DOLU).any()
    assert grid[z_satir(2.7), x_sutun(0.0)] == BOS
    assert set(np.unique(grid)) <= {BOS, DOLU, BILINMEYEN}


def test_fuzyon_iki_poz_tutarli() -> None:
    """Aynı sahne iki farklı pozdan işlendiğinde zemin vokselleri aynı düzlemde kalmalı."""
    harita = SemantikHarita(FuzyonAyar(adim_px=2, en_az_oy=1))
    for T in (poz(0, 0, 0, 0), poz(20, 0.3, 0, 0.5)):
        _, derinlik, sinif = render(T)
        harita.isle(derinlik, sinif, IC, T)
    merkez, s = harita.vokseller()
    assert np.all(np.abs(merkez[s == ZEMIN, 1] - 1.0) <= 0.05)


def test_kaydet(tmp_path: Path) -> None:
    harita = SemantikHarita()
    _, derinlik, sinif = render(np.eye(4))
    harita.isle(derinlik, sinif, IC, np.eye(4))
    harita.isle(derinlik, sinif, IC, np.eye(4))
    harita.kaydet(tmp_path)
    grid = cv2.imread(str(tmp_path / "harita_occupancy.png"), cv2.IMREAD_UNCHANGED)
    assert grid.ndim == 2 and grid.dtype == np.uint8
    ply = (tmp_path / "harita_vokseller.ply").read_bytes()
    n = len(harita.vokseller()[0])
    assert f"element vertex {n}".encode() in ply and len(ply.split(b"end_header\n", 1)[1]) == n * 15
