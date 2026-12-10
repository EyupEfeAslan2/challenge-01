"""degerlendir.py'nin sahte modelle uçtan uca testi: sonuc.json, calistir.py'nin şemasına uymalı."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.ayarlar import SINIFLAR
from src.degerlendir import main


def kucuk_test_seti(kok: Path, adet: int = 3) -> Path:
    rng = np.random.default_rng(0)
    (kok / "goruntuler").mkdir(parents=True)
    (kok / "maskeler").mkdir()
    (kok / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
    for i in range(adet):
        cv2.imwrite(str(kok / "goruntuler" / f"ornek_{i}.png"), rng.integers(0, 256, (120, 160, 3), dtype=np.uint8))
        maske = rng.integers(0, 6, (120, 160)).astype(np.uint8)
        maske[:5] = 255
        cv2.imwrite(str(kok / "maskeler" / f"ornek_{i}.png"), maske)
    return kok


def test_sonuc_json_semasi(sahte_modeller: dict[str, Path], tmp_path: Path) -> None:
    test_seti = kucuk_test_seti(tmp_path / "test-seti")
    cikti = tmp_path / "cikti"
    kod = main(["--test-seti", str(test_seti), "--cikti", str(cikti), "--model", str(sahte_modeller["argmax"]),
                "--isinma", "1", "--ornek-gorsel", "2"])
    assert kod == 0
    sonuc = json.loads((cikti / "sonuc.json").read_text(encoding="utf-8"))
    # olcum/calistir.py sonucu_dogrula() ile aynı kurallar
    assert isinstance(sonuc["metrik_adi"], str) and sonuc["metrik_adi"].strip()
    assert "SAHTE" in sonuc["metrik_adi"]
    for alan in ("metrik_degeri", "fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi"):
        assert isinstance(sonuc[alan], (int, float)) and not isinstance(sonuc[alan], bool)
        assert math.isfinite(sonuc[alan])
    assert sonuc["ornek_sayisi"] == 3 and 0.0 <= sonuc["metrik_degeri"] <= 1.0
    assert all(isinstance(k, str) and math.isfinite(v) for k, v in sonuc["ek_metrikler"].items())
    assert len(list((cikti / "ornekler").glob("*.jpg"))) == 2


def test_yanlis_sinif_listesi_durdurur(sahte_modeller: dict[str, Path], tmp_path: Path) -> None:
    test_seti = kucuk_test_seti(tmp_path / "test-seti", 1)
    (test_seti / "siniflar.txt").write_text("a\nb\n", encoding="utf-8")
    try:
        main(["--test-seti", str(test_seti), "--cikti", str(tmp_path / "c"), "--model", str(sahte_modeller["argmax"])])
    except SystemExit as hata:
        assert "siniflar.txt" in str(hata)
    else:
        raise AssertionError("SystemExit bekleniyordu")


def test_sekans_ve_ate(sahte_modeller: dict[str, Path], tmp_path: Path) -> None:
    """test-seti/sekanslar/ varsa odometri + füzyon çalışmalı, gt.txt varsa ATE yazılmalı."""
    from src.geometri import tum_yaz
    from src.testler.sahne import poz, render
    from src.veri import IcParametreler

    IC = IcParametreler(600.0, 600.0, 319.5, 239.5, 640, 480)  # D435i çözünürlüğü; odometri 0.5 ölçekle çalışır

    test_seti = kucuk_test_seti(tmp_path / "test-seti", 1)
    kok = test_seti / "sekanslar" / "seq01"
    (kok / "renk").mkdir(parents=True)
    (kok / "derinlik").mkdir()
    satirlar, pozlar, zamanlar = ["kare,zaman,renk,derinlik"], [], []
    for i in range(8):
        T = poz(1.0 * i, 0.02 * i, 0.0, 0.04 * i)
        renk, derinlik, _ = render(T, IC)
        ad = f"seq01_{i:06d}.png"
        cv2.imwrite(str(kok / "renk" / ad), renk)
        cv2.imwrite(str(kok / "derinlik" / ad), np.round(derinlik * 1000).astype(np.uint16))
        satirlar.append(f"{i},{i / 30:.6f},renk/{ad},derinlik/{ad}")
        pozlar.append(T)
        zamanlar.append(i / 30)
    (kok / "zaman.csv").write_text("\n".join(satirlar) + "\n")
    (kok / "kalibrasyon.json").write_text(json.dumps({
        "fx": IC.fx, "fy": IC.fy, "cx": IC.cx, "cy": IC.cy, "genislik": IC.genislik, "yukseklik": IC.yukseklik,
        "depth_scale": 0.001}))
    tum_yaz(kok / "gt.txt", np.array(zamanlar), np.array(pozlar))

    cikti = tmp_path / "cikti"
    assert main(["--test-seti", str(test_seti), "--cikti", str(cikti), "--model", str(sahte_modeller["argmax"]),
                 "--isinma", "0", "--ornek-gorsel", "0"]) == 0
    ek = json.loads((cikti / "sonuc.json").read_text(encoding="utf-8"))["ek_metrikler"]
    assert ek["odometri_basari_orani"] == 1.0
    assert ek["ate_rmse_m"] < 0.02  # mm'ye yuvarlanmış derinlikle
    assert (cikti / "sekanslar" / "seq01_occupancy.png").is_file()
    assert (cikti / "sekanslar" / "seq01_yorunge.txt").is_file()
