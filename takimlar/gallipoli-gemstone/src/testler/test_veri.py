"""OpenLORIS ve kendi kayıt okuyucularının geçici klasörlerde üretilen sahte sekanslarla testleri."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.veri import IcParametreler
from src.veri.kayit import KayitSekansi
from src.veri.openloris import OpenlorisAyar, OpenlorisSekans, kalibrasyon_oku


def openloris_sekansi(kok: Path, liste_dosyali: bool = True) -> Path:
    (kok / "color").mkdir(parents=True)
    (kok / "aligned_depth").mkdir()
    renk_satirlari, derinlik_satirlari = ["# timestamp filename"], ["# timestamp filename"]
    for i in range(5):
        zr, zd = 1560000000.0 + i / 30, 1560000000.0 + i / 30 + 0.003  # derinlik 3 ms geç
        cv2.imwrite(str(kok / "color" / f"{zr:.6f}.png"), np.full((48, 64, 3), i * 10, np.uint8))
        cv2.imwrite(str(kok / "aligned_depth" / f"{zd:.6f}.png"), np.full((48, 64), 1000 + i, np.uint16))
        renk_satirlari.append(f"{zr:.6f} color/{zr:.6f}.png")
        derinlik_satirlari.append(f"{zd:.6f} aligned_depth/{zd:.6f}.png")
    if liste_dosyali:
        (kok / "color.txt").write_text("\n".join(renk_satirlari) + "\n")
        (kok / "aligned_depth.txt").write_text("\n".join(derinlik_satirlari) + "\n")
    (kok / "sensors.yaml").write_text(
        "%YAML:1.0\nd400_fisheye:\n  fx: 1.0\nd400_color:\n  width: 64\n  height: 48\n"
        "  intrinsics: [611.5, 610.9, 319.2, 240.7]\n"
    )
    (kok / "groundtruth.txt").write_text("# t tx ty tz qx qy qz qw\n1560000000.0 0 0 0 0 0 0 1\n1560000000.1 1 0 0 0 0 0 1\n")
    return kok


@pytest.mark.parametrize("liste_dosyali", [True, False])
def test_openloris_okuyucu(tmp_path: Path, liste_dosyali: bool) -> None:
    kok = openloris_sekansi(tmp_path / "office1-1", liste_dosyali)
    oncesi = sorted(p.relative_to(kok) for p in kok.rglob("*"))
    sekans = OpenlorisSekans(kok)
    assert len(sekans) == 5
    # Bölüm seçimi: d400_fisheye'daki fx: 1.0 değil, d400_color'daki değerler okunmalı
    assert sekans.ic == IcParametreler(611.5, 610.9, 319.2, 240.7, 64, 48, 0.001)
    kareler = list(sekans.kareler())
    assert kareler[2].renk.shape == (48, 64, 3) and kareler[2].renk[0, 0, 0] == 20
    assert kareler[2].derinlik.dtype == np.float32 and kareler[2].derinlik[0, 0] == pytest.approx(1.002)
    z, p = sekans.gercek_yorunge()
    assert len(z) == 2 and p[1, 0] == 1.0
    # Salt okunur: klasöre hiçbir dosya eklenmemeli
    assert sorted(p.relative_to(kok) for p in kok.rglob("*")) == oncesi


def test_openloris_kalibrasyon_bicimleri(tmp_path: Path) -> None:
    yol = tmp_path / "k.yaml"
    yol.write_text("color:\n  fx: 600\n  fy: 601\n  cx: 320.5\n  cy: 240.5\n  width: 640\n  height: 480\n")
    assert kalibrasyon_oku(yol, OpenlorisAyar()) == IcParametreler(600, 601, 320.5, 240.5, 640, 480)
    yol.write_text("camera_matrix:\n  rows: 3\n  cols: 3\n  data: [ 600., 0., 320., 0., 602., 240., 0., 0., 1. ]\n")
    ic = kalibrasyon_oku(yol, OpenlorisAyar())
    assert (ic.fx, ic.fy, ic.cx, ic.cy) == (600, 602, 320, 240)
    yol.write_text("bos: 1\n")
    with pytest.raises(ValueError):
        kalibrasyon_oku(yol, OpenlorisAyar())


def test_openloris_elle_ic_parametre(tmp_path: Path) -> None:
    kok = openloris_sekansi(tmp_path / "s")
    (kok / "sensors.yaml").unlink()
    ic = IcParametreler(500, 500, 32, 24, 64, 48)
    assert OpenlorisSekans(kok, OpenlorisAyar(ic=ic)).ic == ic


def test_kayit_okuyucu(tmp_path: Path) -> None:
    kok = tmp_path / "seq01"
    (kok / "renk").mkdir(parents=True)
    (kok / "derinlik").mkdir()
    satirlar = ["kare,zaman,renk,derinlik"]
    for i in range(4):
        ad = f"seq01_{i:06d}.png"
        cv2.imwrite(str(kok / "renk" / ad), np.zeros((48, 64, 3), np.uint8))
        cv2.imwrite(str(kok / "derinlik" / ad), np.full((48, 64), 1500, np.uint16))
        satirlar.append(f"{i},{i / 30:.6f},renk/{ad},derinlik/{ad}")
    (kok / "zaman.csv").write_text("\n".join(satirlar) + "\n")
    (kok / "imu.csv").write_text("zaman,tur,x,y,z\n0.0,gyro,0.1,0,0\n0.0,accel,0,9.8,0\n")
    (kok / "kalibrasyon.json").write_text(json.dumps(
        {"fx": 600, "fy": 600, "cx": 32, "cy": 24, "genislik": 64, "yukseklik": 48, "depth_scale": 0.001}))
    sekans = KayitSekansi(kok, adim=2)
    assert len(sekans) == 2 and sekans.gercek_yorunge() is None
    kareler = list(sekans.kareler())
    assert kareler[1].zaman == pytest.approx(2 / 30, abs=1e-6) and kareler[0].derinlik[0, 0] == pytest.approx(1.5)
    assert sekans.imu().shape == (2, 5)


def test_ic_parametre_olcekleme() -> None:
    ic = IcParametreler(600, 600, 319.5, 239.5, 640, 480).olcekle(0.5)
    assert (ic.fx, ic.cx, ic.cy, ic.genislik, ic.yukseklik) == (300, 159.5, 119.5, 320, 240)
